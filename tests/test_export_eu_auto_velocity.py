"""Offline tests for EU Auto YouTube velocity exporter & atomic Bronze merge."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from intel_core.schemas import compute_asset_id

from scripts.export_eu_auto_velocity import _build_t0_features, run_export

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_export_eu_auto_velocity_from_cache_and_atomic_merge(tmp_path: Path) -> None:
    lh = tmp_path / "real_eu_auto"
    raw_cache = lh / "bronze" / "raw_cache"
    raw_cache.mkdir(parents=True, exist_ok=True)

    # Pre-seed paid_occurrences.parquet + asset_context.json (Meta row)
    meta_asset_id = compute_asset_id("https://www.facebook.com/ads/library/?id=1001")
    pd.DataFrame(
        [
            {
                "occurrence_id": "meta_1001_DE_2026-10-05",
                "event_date": "2026-10-05",
                "country_raw": "DE",
                "brand_raw": "BMW",
                "candidate_brand_ids": ["BMW"],
                "asset_id": meta_asset_id,
                "phash": None,
                "media_type": "image",
                "media_uri": f"media/{meta_asset_id}.jpg",
                "aspect_ratio": "4:5",
                "duration_sec": None,
                "source_connector": "meta_ad_lib_eu",
                "channel_group": "meta_paid",
                "publisher_name": "Facebook",
                "campaign_id": "meta_apify_1001",
                "raw_impressions": 13500,
                "raw_reach_est": 10000,
                "raw_eu_total_reach": 10000,
                "snapshot_ts": "2026-10-05T12:00:00+00:00",
                "is_weekly_interpolated": False,
                "raw_spend_local": 114.75,
                "currency": "EUR",
                "is_spend_modeled": True,
            }
        ]
    ).to_parquet(raw_cache / "paid_occurrences.parquet", index=False)

    (lh / "bronze" / "asset_context.json").write_text(
        json.dumps(
            {
                meta_asset_id: {
                    "ad_copy": "BMW iX3 Meta copy",
                    "channel_group": "meta_paid",
                    "platform_url": "https://www.facebook.com/ads/library/?id=1001",
                    "page_name": "BMW",
                    "is_fallback_card": True,
                }
            }
        ),
        encoding="utf-8",
    )

    channels = [
        {
            "channel_id": "UC_BMW_TEST",
            "channel_title": "BMW",
            "subscriber_count": 1500000,
            "topic_category": "Vehicles",
            "tier": "mega",
            "country": "DE",
        },
        {
            "channel_id": "UC_POR_TEST",
            "channel_title": "Porsche",
            "subscriber_count": 1100000,
            "topic_category": "Vehicles",
            "tier": "mega",
            "country": "DE",
        },
    ]
    videos = [
        {
            "video_id": f"vid_{i}",
            "channel_id": "UC_BMW_TEST" if i % 2 == 0 else "UC_POR_TEST",
            "channel_title": "BMW" if i % 2 == 0 else "Porsche",
            "published_at": f"2026-10-0{1 + (i % 7)}T10:00:00+00:00",
            "published_epoch": 1790848800 + i * 86400,
            "title": f"EU Auto EV Showcase {i}",
            "description": "800V charging telemetry",
            "duration_seconds": 35 if i % 3 == 0 else 180,
            "is_short": bool(i % 3 == 0),
            "tags_count": 3,
            "channel_subscriber_count": 1200000,
            "target_views_7d": 50000 + i * 10000,
            "target_likes_7d": 2000 + i * 100,
            "target_comments_7d": 150 + i * 10,
            "target_weighted_engagement": float(50000 + i * 12000),
        }
        for i in range(6)
    ]
    (raw_cache / "youtube_channels.json").write_text(json.dumps(channels), encoding="utf-8")
    (raw_cache / "youtube_videos.json").write_text(json.dumps(videos), encoding="utf-8")

    registry = REPO_ROOT / "configs" / "eu_auto_channels_registry.yaml"
    res1 = run_export(
        lakehouse_dir=lh,
        registry_path=registry,
        skip_thumbnails=True,
    )
    res2 = run_export(
        lakehouse_dir=lh,
        registry_path=registry,
        skip_thumbnails=True,
    )

    assert res1["status"] == "SUCCESS"
    assert res1["merged_bronze_rows"] == res2["merged_bronze_rows"]

    bronze_df = pd.read_parquet(lh / "bronze" / "ad_occurrences.parquet")
    assert bronze_df["occurrence_id"].is_unique
    yt_rows = bronze_df[bronze_df["channel_group"] == "youtube_paid"]
    assert not yt_rows.empty
    assert (yt_rows["source_connector"] == "youtube_organic").all()
    assert (yt_rows["is_spend_modeled"] == True).all()  # noqa: E712

    ctx = json.loads((lh / "bronze" / "asset_context.json").read_text(encoding="utf-8"))
    assert meta_asset_id in ctx
    yt_asset_id = compute_asset_id("https://www.youtube.com/watch?v=vid_0")
    assert ctx[yt_asset_id]["channel_group"] == "youtube_paid"

    scores_df = pd.read_parquet(lh / "gold" / "velocity_artifacts" / "velocity_scores.parquet")
    assert len(scores_df) == 6
    assert (lh / "gold" / "velocity_artifacts" / "drift_report.json").exists()


def test_pilot_bmw_cache_does_not_poison_full_live_export(tmp_path: Path) -> None:
    class _FakeChannelsAPI:
        def __init__(self, requested_handles: list[str]) -> None:
            self._requested_handles = requested_handles

        def list(self, *, forHandle: str, **kwargs: Any) -> dict[str, str]:
            self._requested_handles.append(forHandle)
            return {"handle": forHandle}

    class _FakeService:
        def __init__(self, requested_handles: list[str]) -> None:
            self._channels_api = _FakeChannelsAPI(requested_handles)

        def channels(self) -> _FakeChannelsAPI:
            return self._channels_api

    class _FakeYTClient:
        def __init__(self) -> None:
            self.requested_handles: list[str] = []
            self.service = _FakeService(self.requested_handles)

        def _execute_with_retry(self, req: dict[str, str], quota_cost: int = 1) -> dict[str, Any]:
            handle = req["handle"]
            cid = f"UC_{handle.upper()}"
            return {
                "items": [
                    {
                        "id": cid,
                        "snippet": {"title": handle, "publishedAt": "2020-01-01T00:00:00Z"},
                        "statistics": {"subscriberCount": "1000000", "videoCount": "50", "viewCount": "5000000"},
                        "contentDetails": {"relatedPlaylists": {"uploads": f"UU_{handle.upper()}"}},
                    }
                ]
            }

        def fetch_playlist_video_ids(self, playlist_id: str, max_videos: int = 15) -> list[dict[str, str]]:
            slug = playlist_id.removeprefix("UU_").lower()
            return [{"video_id": f"vid_{slug}_0"}]

        def fetch_video_details(
            self,
            video_ids: list[str],
            channel_metadata_map: dict[str, dict[str, Any]],
        ) -> list[dict[str, Any]]:
            by_slug = {
                ch["uploads_playlist_id"].removeprefix("UU_").lower(): ch
                for ch in channel_metadata_map.values()
            }
            rows: list[dict[str, Any]] = []
            for idx, vid in enumerate(video_ids):
                slug = vid.removeprefix("vid_").rsplit("_", 1)[0]
                ch = by_slug[slug]
                rows.append(
                    {
                        "video_id": vid,
                        "channel_id": ch["channel_id"],
                        "channel_title": ch["channel_title"],
                        "published_at": f"2026-10-0{1 + (idx % 7)}T10:00:00+00:00",
                        "published_epoch": 1790848800 + idx * 86400,
                        "title": f"{ch['channel_title']} EV Showcase",
                        "description": "800V charging telemetry",
                        "duration_seconds": 45,
                        "is_short": True,
                        "tags_count": 3,
                        "channel_subscriber_count": ch["subscriber_count"],
                        "target_views_7d": 50000 + idx * 5000,
                        "target_likes_7d": 2000,
                        "target_comments_7d": 150,
                        "target_weighted_engagement": float(50000 + idx * 5000),
                    }
                )
            return rows

    lh = tmp_path / "real_eu_auto"
    registry = REPO_ROOT / "configs" / "eu_auto_channels_registry.yaml"
    fake = _FakeYTClient()

    pilot_res = run_export(
        lakehouse_dir=lh,
        registry_path=registry,
        brands=["BMW"],
        skip_thumbnails=True,
        yt_client=fake,  # type: ignore[arg-type]
    )
    assert pilot_res["status"] == "SUCCESS"
    raw_cache = lh / "bronze" / "raw_cache"
    assert (raw_cache / "youtube_videos_bmw.json").exists()
    assert (raw_cache / "youtube_channels_bmw.json").exists()
    assert not (raw_cache / "youtube_videos.json").exists()
    pilot_handles = list(fake.requested_handles)
    assert pilot_handles

    fake.requested_handles.clear()
    live_res = run_export(
        lakehouse_dir=lh,
        registry_path=registry,
        brands=None,
        skip_thumbnails=True,
        yt_client=fake,  # type: ignore[arg-type]
    )
    assert live_res["status"] == "SUCCESS"
    for h in pilot_handles:
        assert h not in fake.requested_handles
    assert fake.requested_handles  # Mercedes-Benz, Audi, Porsche handles fetched

    bronze_df = pd.read_parquet(lh / "bronze" / "ad_occurrences.parquet")
    assert {"BMW", "Mercedes-Benz", "Audi", "Porsche"}.issubset(set(bronze_df["brand_raw"].unique()))


def test_t0_breakout_threshold_excludes_future_holdout() -> None:
    rows = [
        {
            "video_id": f"v_{i:02d}",
            "channel_id": "UC_TEST",
            "channel_title": "BMW",
            "published_at": f"2026-10-{1 + i:02d}T10:00:00+00:00",
            "published_epoch": 1790848800 + i * 86400,
            "title": f"Video {i}",
            "is_short": False,
            "channel_subscriber_count": 1000000,
            "target_views_7d": 1000 + i * 200,
            "target_weighted_engagement": float(1000 + i * 200),
        }
        for i in range(10)
    ]
    base_df = pd.DataFrame(rows)
    spiked_df = base_df.copy()
    spiked_df.loc[7:, "target_views_7d"] = 10_000_000

    feat_base = _build_t0_features(base_df)
    feat_spiked = _build_t0_features(spiked_df)
    assert feat_base["is_breakout"].iloc[:7].tolist() == feat_spiked["is_breakout"].iloc[:7].tolist()


def test_resolve_channels_skips_empty_or_404_playlists() -> None:
    from scripts.export_eu_auto_velocity import _resolve_channels_and_fetch

    class _FakeResp:
        def __init__(self, status: int) -> None:
            self.status = status

    class _PlaylistNotFoundError(RuntimeError):
        def __init__(self) -> None:
            super().__init__("HttpError 404 playlistNotFound")
            self.resp = _FakeResp(404)

    class _ChannelsAPI:
        def list(self, *, forHandle: str, **kwargs: Any) -> dict[str, str]:
            return {"handle": forHandle}

    class _Service:
        def channels(self) -> _ChannelsAPI:
            return _ChannelsAPI()

    class _StubYTClient:
        def __init__(self) -> None:
            self.service = _Service()
            self.playlist_calls: list[str] = []

        def _execute_with_retry(self, req: dict[str, str], quota_cost: int = 1) -> dict[str, Any]:
            h = req["handle"]
            vcount = "0" if h == "empty_ch" else "25"
            return {
                "items": [
                    {
                        "id": f"UC_{h}",
                        "snippet": {"title": h, "publishedAt": "2020-01-01T00:00:00Z"},
                        "statistics": {"subscriberCount": "1000", "videoCount": vcount, "viewCount": "5000"},
                        "contentDetails": {"relatedPlaylists": {"uploads": f"UU_{h}"}},
                    }
                ]
            }

        def fetch_playlist_video_ids(self, playlist_id: str, max_videos: int = 15) -> list[dict[str, str]]:
            self.playlist_calls.append(playlist_id)
            if playlist_id == "UU_missing_pl":
                raise _PlaylistNotFoundError()
            return [{"video_id": "vid_ok_1"}]

        def fetch_video_details(
            self, video_ids: list[str], channel_metadata_map: dict[str, dict[str, Any]]
        ) -> list[dict[str, Any]]:
            ch = channel_metadata_map["UC_good_ch"]
            return [
                {
                    "video_id": video_ids[0],
                    "channel_id": ch["channel_id"],
                    "channel_title": ch["channel_title"],
                    "published_at": "2026-10-01T10:00:00+00:00",
                    "published_epoch": 1790848800,
                    "title": "Good Video",
                    "description": "",
                    "duration_seconds": 30,
                    "is_short": False,
                    "tags_count": 1,
                    "channel_subscriber_count": 1000,
                    "target_views_7d": 5000,
                    "target_likes_7d": 100,
                    "target_comments_7d": 10,
                    "target_weighted_engagement": 5000.0,
                }
            ]

    yt = _StubYTClient()
    vdf, cdf = _resolve_channels_and_fetch(
        [
            {"brand_id": "BMW", "channel_title": "Empty", "handle": "@empty_ch", "country": "DE"},
            {"brand_id": "BMW", "channel_title": "Missing", "handle": "@missing_pl", "country": "DE"},
            {"brand_id": "BMW", "channel_title": "Good", "handle": "@good_ch", "country": "DE"},
        ],
        max_videos_per_channel=15,
        yt_client=yt,  # type: ignore[arg-type]
    )
    assert "UU_empty_ch" not in yt.playlist_calls
    assert "UU_missing_pl" in yt.playlist_calls
    assert len(cdf) == 3
    assert len(vdf) == 1
    assert vdf.iloc[0]["video_id"] == "vid_ok_1"
