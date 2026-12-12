"""Cache-first EU Automotive YouTube ingestion, atomic Bronze merge, and velocity/drift export."""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import re
import textwrap
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from intel_core.media import compute_phash_hex, infer_aspect_ratio
from intel_core.schemas import (
    canonicalize_brand_id,
    compute_asset_id,
    iso_week_start,
    normalize_country_iso,
)
from PIL import Image, ImageDraw
from sklearn.linear_model import LogisticRegression

from intel_velocity.evaluation.exports import export_gold_velocity_artifacts
from intel_velocity.features.feature_pipeline import FeaturePipeline
from intel_velocity.ingest.schemas import T0QuarantineValidator
from intel_velocity.ingest.youtube_client import YouTubeClient
from intel_velocity.monitoring.drift_psi import calculate_categorical_psi, calculate_psi

logger = logging.getLogger(__name__)


def _brand_cache_slug(brand: str) -> str:
    canon = canonicalize_brand_id(brand) or str(brand)
    return re.sub(r"[^a-z0-9_-]+", "_", canon.lower()).strip("_") or "unknown"


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False, engine="pyarrow")
    os.replace(tmp, path)


def _merge_asset_context(context_path: Path, updates: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    existing: dict[str, dict[str, Any]] = {}
    if context_path.exists():
        try:
            loaded = json.loads(context_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except Exception:
            existing = {}
    merged = {**existing, **updates}
    _atomic_write_json(context_path, merged)
    return merged


def _render_yt_fallback_card(
    target_path: Path,
    *,
    asset_id: str,
    brand: str,
    title: str,
) -> str:
    palette = {
        "BMW": (22, 88, 168),
        "Mercedes-Benz": (46, 56, 72),
        "Audi": (153, 27, 45),
        "Porsche": (132, 98, 28),
    }.get(brand, (51, 65, 85))
    img = Image.new("RGB", (480, 270), color=palette)
    draw = ImageDraw.Draw(img)
    draw.rectangle([12, 12, 468, 258], outline=(226, 232, 240), width=2)
    lines = [
        f"YOUTUBE OEM: {brand}",
        f"ASSET: {asset_id[:16]}...",
        "",
        *textwrap.wrap((title or "YouTube Video Creative")[:160], width=42)[:5],
    ]
    y = 26
    for line in lines:
        draw.text((24, y), line, fill=(248, 250, 252))
        y += 26
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = target_path.with_suffix(".jpg.tmp")
    img.save(tmp, format="JPEG", quality=88)
    os.replace(tmp, target_path)
    return "16:9"


def stage_youtube_thumbnail(
    asset_id: str,
    video_id: str,
    media_dir: Path,
    *,
    brand: str,
    title: str,
    skip_thumbnails: bool = False,
    refresh: bool = False,
    existing_context: dict[str, Any] | None = None,
) -> tuple[str, str, str | None, bool]:
    media_dir.mkdir(parents=True, exist_ok=True)
    rel_uri = f"media/{asset_id}.jpg"
    dest = media_dir / f"{asset_id}.jpg"

    if dest.exists() and not refresh:
        try:
            with Image.open(dest) as im:
                ar = infer_aspect_ratio(*im.size)
                is_fallback = bool((existing_context or {}).get("is_fallback_card", False))
                phash = None if is_fallback else compute_phash_hex(im)
                return rel_uri, ar, phash, is_fallback
        except Exception:
            pass

    if not skip_thumbnails and video_id:
        thumb_url = f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg"
        try:
            req = urllib.request.Request(thumb_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = resp.read()
            with Image.open(io.BytesIO(data)) as raw_im:
                rgb = raw_im.convert("RGB")
                rgb.thumbnail((640, 640), Image.Resampling.LANCZOS)
                ar = infer_aspect_ratio(*rgb.size)
                phash = compute_phash_hex(rgb)
                tmp = dest.with_suffix(".jpg.tmp")
                rgb.save(tmp, format="JPEG", quality=88)
                os.replace(tmp, dest)
            return rel_uri, ar, phash, False
        except Exception as exc:
            logger.debug("YouTube thumbnail fetch failed for %s (%s); using fallback card.", video_id, exc)

    ar = _render_yt_fallback_card(dest, asset_id=asset_id, brand=brand, title=title)
    return rel_uri, ar, None, True


def _resolve_channels_and_fetch(
    registry_entries: list[dict[str, Any]],
    *,
    max_videos_per_channel: int,
    yt_client: YouTubeClient | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    client = yt_client or YouTubeClient()
    if client.service is None:
        raise ValueError("YOUTUBE_API_KEY is required to fetch uncached YouTube EU Auto videos.")

    resolved_meta: list[dict[str, Any]] = []
    entry_by_cid: dict[str, dict[str, Any]] = {}

    explicit_ids = [str(e["channel_id"]) for e in registry_entries if e.get("channel_id")]
    if explicit_ids:
        for meta in client.fetch_channel_metadata(explicit_ids):
            resolved_meta.append(meta)

    for entry in registry_entries:
        if entry.get("channel_id"):
            entry_by_cid[str(entry["channel_id"])] = entry
            continue
        handle = str(entry.get("handle") or "").lstrip("@").strip()
        if not handle:
            continue
        req = client.service.channels().list(
            part="snippet,contentDetails,statistics,topicDetails",
            forHandle=handle,
            maxResults=1,
        )
        resp = client._execute_with_retry(req, quota_cost=1)
        items = resp.get("items", [])
        if not items:
            logger.warning("Could not resolve YouTube handle @%s", handle)
            continue
        item = items[0]
        cid = str(item.get("id", ""))
        snippet = item.get("snippet", {})
        stats = item.get("statistics", {})
        content = item.get("contentDetails", {})
        uploads_id = (content.get("relatedPlaylists") or {}).get("uploads") or (
            "UU" + cid[2:] if cid.startswith("UC") else cid
        )
        now_utc = datetime.now(timezone.utc).isoformat()
        meta = {
            "channel_id": cid,
            "channel_title": entry.get("channel_title") or snippet.get("title", ""),
            "subscriber_count": int(stats.get("subscriberCount") or 0),
            "video_count": int(stats.get("videoCount") or 0),
            "view_count": int(stats.get("viewCount") or 0),
            "uploads_playlist_id": uploads_id,
            "topic_category": entry.get("topic_category", "Vehicles"),
            "tier": entry.get("tier", "mid"),
            "country": entry.get("country", "DE"),
            "created_at": snippet.get("publishedAt", now_utc),
            "ingested_at": now_utc,
        }
        resolved_meta.append(meta)
        entry_by_cid[cid] = entry

    channel_map = {ch["channel_id"]: ch for ch in resolved_meta}
    all_vids: list[str] = []
    for ch in resolved_meta:
        if int(ch.get("video_count") or 0) <= 0:
            logger.warning(
                "Skipping YouTube channel %s (%s): video_count=0",
                ch.get("channel_title"),
                ch.get("channel_id"),
            )
            continue
        try:
            items = client.fetch_playlist_video_ids(
                ch["uploads_playlist_id"], max_videos=max_videos_per_channel
            )
        except Exception as exc:
            status_code = getattr(getattr(exc, "resp", None), "status", None)
            if status_code == 404 or "playlistNotFound" in str(exc):
                logger.warning(
                    "Skipping YouTube uploads playlist %s (%s): %s",
                    ch.get("uploads_playlist_id"),
                    ch.get("channel_title"),
                    exc,
                )
                continue
            raise
        all_vids.extend([it["video_id"] for it in items])

    records = client.fetch_video_details(all_vids, channel_metadata_map=channel_map) if all_vids else []
    videos_df = pd.DataFrame(records)
    channels_df = pd.DataFrame(resolved_meta)
    if not videos_df.empty:
        videos_df = videos_df.sort_values(by=["published_epoch", "video_id"]).reset_index(drop=True)
        videos_df["published_at"] = pd.to_datetime(videos_df["published_at"], format="ISO8601", utc=True)
    if not channels_df.empty:
        channels_df["created_at"] = pd.to_datetime(channels_df["created_at"], format="ISO8601", utc=True)
    return videos_df, channels_df


def _build_t0_features(videos_df: pd.DataFrame) -> pd.DataFrame:
    """Computes strictly causal point-in-time (t0) rolling channel features per video."""
    work = videos_df.sort_values(["published_epoch", "video_id"]).reset_index(drop=True).copy()
    work["published_at_dt"] = pd.to_datetime(work["published_at"], utc=True)

    hist_avg_eng: list[float] = []
    hist_std_eng: list[float] = []
    hist_avg_views: list[float] = []
    blitz_24h: list[int] = []
    blitz_7d: list[int] = []
    hrs_since_last: list[float] = []
    fmt_vol: list[float] = []

    for idx, row in work.iterrows():
        cid = str(row["channel_id"])
        epoch = int(row["published_epoch"])
        prior = work.iloc[:idx]
        ch_prior = prior[prior["channel_id"] == cid]
        prior_30d = ch_prior[ch_prior["published_epoch"] >= (epoch - 30 * 86400)]

        if not prior_30d.empty:
            eng = prior_30d["target_weighted_engagement"].astype(float)
            avg_e = float(eng.mean())
            std_e = float(eng.std(ddof=0)) if len(eng) > 1 else 0.0
            avg_v = float(prior_30d["target_views_7d"].astype(float).mean())
            p_short = float(prior_30d["is_short"].astype(float).mean())
            vol = float(1.0 - abs(2.0 * p_short - 1.0))
        else:
            avg_e = 0.0
            std_e = 0.0
            avg_v = 0.0
            vol = 0.0

        b24 = int((ch_prior["published_epoch"] >= (epoch - 86400)).sum()) if not ch_prior.empty else 0
        b7d = int((ch_prior["published_epoch"] >= (epoch - 7 * 86400)).sum()) if not ch_prior.empty else 0
        hrs = float((epoch - int(ch_prior["published_epoch"].max())) / 3600.0) if not ch_prior.empty else 168.0

        hist_avg_eng.append(round(avg_e, 4))
        hist_std_eng.append(round(std_e, 4))
        hist_avg_views.append(round(avg_v, 2))
        blitz_24h.append(b24)
        blitz_7d.append(b7d)
        hrs_since_last.append(round(max(0.0, hrs), 2))
        fmt_vol.append(round(vol, 4))

    titles = work["title"].fillna("").astype(str)
    work["channel_historical_avg_engagement_30d"] = hist_avg_eng
    work["channel_historical_std_engagement_30d"] = hist_std_eng
    work["channel_historical_avg_views_30d"] = hist_avg_views
    work["channel_upload_blitz_24h"] = blitz_24h
    work["channel_upload_blitz_7d"] = blitz_7d
    work["hours_since_last_upload"] = hrs_since_last
    work["channel_format_volatility_30d"] = fmt_vol
    work["title_length_chars"] = titles.str.len().astype(int)
    work["title_word_count"] = titles.str.split().str.len().astype(int)
    work["publish_hour_of_day"] = work["published_at_dt"].dt.hour.astype(int)
    work["publish_day_of_week"] = work["published_at_dt"].dt.dayofweek.astype(int)
    work["is_weekend"] = work["publish_day_of_week"].isin([5, 6]).astype(int)
    work["channel_subscriber_count"] = pd.to_numeric(
        work.get("channel_subscriber_count", 0), errors="coerce"
    ).fillna(0.0)

    # Derive ground-truth breakout label strictly AFTER t0 features are computed
    # Compute cutoff strictly on the chronological training split to avoid holdout leakage.
    split_idx = max(2, int(len(work) * 0.7))
    train_med_views = (
        float(work.iloc[:split_idx]["target_views_7d"].median())
        if not work.empty
        else 0.0
    )
    work["is_breakout"] = (
        work["target_views_7d"].astype(float) > max(1.0, train_med_views * 1.5)
    ).astype(int)
    return work


def _score_videos(feat_df: pd.DataFrame) -> tuple[np.ndarray, float, np.ndarray, list[str]]:
    fp = FeaturePipeline(n_text_components=min(16, max(2, len(feat_df) - 1)), random_state=42)
    split_idx = max(2, int(len(feat_df) * 0.7))
    train_slice = feat_df.iloc[:split_idx]
    X_train = fp.fit_transform(train_slice)
    X_all = fp.transform(feat_df)
    feature_names = fp.get_feature_names_out()
    T0QuarantineValidator.validate_feature_columns(feature_names)

    y_train = train_slice["is_breakout"].to_numpy(dtype=int)
    alert_threshold = 0.50
    if len(np.unique(y_train)) >= 2 and len(train_slice) >= 8:
        clf = LogisticRegression(max_iter=500, random_state=42)
        clf.fit(X_train, y_train)
        probs = clf.predict_proba(X_all)[:, 1]
    else:
        # Deterministic t0-only logistic score on tiny pilot batches
        blitz = feat_df["channel_upload_blitz_7d"].to_numpy(dtype=float)
        is_sh = feat_df["is_short"].to_numpy(dtype=float)
        z = 0.35 * (blitz - float(np.mean(blitz))) + 0.25 * is_sh
        probs = 1.0 / (1.0 + np.exp(-z))
    return np.clip(probs, 0.01, 0.99), alert_threshold, X_all, feature_names


def _compute_drift_summary(
    feat_df: pd.DataFrame,
    X_all: np.ndarray,
    feature_names: list[str],
) -> dict[str, Any]:
    mid = max(1, len(feat_df) // 2)
    base_X = X_all[:mid]
    curr_X = X_all[mid:] if mid < len(feat_df) else X_all
    feature_results: dict[str, dict[str, Any]] = {}
    drifted: list[str] = []
    warnings: list[str] = []

    for idx, fname in enumerate(feature_names):
        if fname in {"is_short", "is_weekend"}:
            psi, b_dist, t_dist, cats = calculate_categorical_psi(
                base_X[:, idx].astype(str).tolist(),
                curr_X[:, idx].astype(str).tolist(),
            )
            edges = None
        else:
            psi, b_dist, t_dist, edges = calculate_psi(base_X[:, idx], curr_X[:, idx])
            cats = None
        status = "drift_alert" if psi >= 0.25 else ("warning" if psi >= 0.10 else "stable")
        if status == "drift_alert":
            drifted.append(fname)
        elif status == "warning":
            warnings.append(fname)
        feature_results[fname] = {
            "feature_name": fname,
            "psi": float(psi),
            "status": status,
            "baseline_distribution": b_dist,
            "target_distribution": t_dist,
            "bin_edges": edges,
            "categories": cats,
        }

    psis = [v["psi"] for v in feature_results.values()]
    overall = "drift_alert" if drifted else ("warning" if warnings else "stable")
    return {
        "overall_status": overall,
        "mean_psi": float(np.mean(psis)) if psis else 0.0,
        "max_psi": float(np.max(psis)) if psis else 0.0,
        "drifted_features": drifted,
        "warning_features": warnings,
        "feature_results": feature_results,
        "total_features_monitored": len(feature_results),
        "baseline_sample_size": int(len(base_X)),
        "target_sample_size": int(len(curr_X)),
    }


def run_export(
    *,
    lakehouse_dir: str | Path,
    registry_path: str | Path,
    max_videos_per_channel: int = 15,
    brands: list[str] | None = None,
    refresh_cache: bool = False,
    dry_run: bool = False,
    skip_thumbnails: bool = False,
    yt_client: YouTubeClient | None = None,
) -> dict[str, Any]:
    root = Path(lakehouse_dir).resolve()
    bronze_dir = root / "bronze"
    raw_cache = bronze_dir / "raw_cache"
    media_dir = root / "media"
    context_path = bronze_dir / "asset_context.json"
    gold_vel_dir = root / "gold" / "velocity_artifacts"

    reg_data = yaml.safe_load(Path(registry_path).read_text(encoding="utf-8")) or {}
    channels_cfg = list(reg_data.get("channels", []))
    if brands:
        wanted = {canonicalize_brand_id(b) or b for b in brands}
        channels_cfg = [
            c for c in channels_cfg if (canonicalize_brand_id(c.get("brand_id", "")) or c.get("brand_id")) in wanted
        ]

    brand_groups: dict[str, list[dict[str, Any]]] = {}
    for cfg in channels_cfg:
        bkey = canonicalize_brand_id(str(cfg.get("brand_id") or "")) or str(cfg.get("brand_id") or "unknown")
        brand_groups.setdefault(bkey, []).append(cfg)

    if dry_run:
        cached_brands = [
            b for b in brand_groups if (raw_cache / f"youtube_videos_{_brand_cache_slug(b)}.json").exists()
        ]
        return {
            "status": "DRY_RUN",
            "channels_selected": len(channels_cfg),
            "cached_videos_exists": bool(cached_brands) or (raw_cache / "youtube_videos.json").exists(),
            "cached_brands": cached_brands,
            "lakehouse_dir": str(root),
        }

    legacy_videos_cache = raw_cache / "youtube_videos.json"
    legacy_channels_cache = raw_cache / "youtube_channels.json"
    any_sharded = any(
        (raw_cache / f"youtube_videos_{_brand_cache_slug(b)}.json").exists() for b in brand_groups
    )

    if (
        not refresh_cache
        and brands is None
        and not any_sharded
        and legacy_videos_cache.exists()
        and legacy_channels_cache.exists()
    ):
        videos_df = pd.DataFrame(json.loads(legacy_videos_cache.read_text(encoding="utf-8")))
        channels_df = pd.DataFrame(json.loads(legacy_channels_cache.read_text(encoding="utf-8")))
    else:
        video_parts: list[pd.DataFrame] = []
        channel_parts: list[pd.DataFrame] = []
        for brand_key, brand_cfgs in brand_groups.items():
            slug = _brand_cache_slug(brand_key)
            b_vid_cache = raw_cache / f"youtube_videos_{slug}.json"
            b_ch_cache = raw_cache / f"youtube_channels_{slug}.json"
            if b_vid_cache.exists() and b_ch_cache.exists() and not refresh_cache:
                b_vdf = pd.DataFrame(json.loads(b_vid_cache.read_text(encoding="utf-8")))
                b_cdf = pd.DataFrame(json.loads(b_ch_cache.read_text(encoding="utf-8")))
            else:
                b_vdf, b_cdf = _resolve_channels_and_fetch(
                    brand_cfgs,
                    max_videos_per_channel=max_videos_per_channel,
                    yt_client=yt_client,
                )
                _atomic_write_json(b_vid_cache, b_vdf.to_dict(orient="records"))
                _atomic_write_json(b_ch_cache, b_cdf.to_dict(orient="records"))
            if not b_vdf.empty:
                video_parts.append(b_vdf)
            if not b_cdf.empty:
                channel_parts.append(b_cdf)

        videos_df = pd.concat(video_parts, ignore_index=True) if video_parts else pd.DataFrame()
        if not videos_df.empty:
            videos_df = (
                videos_df.drop_duplicates(subset=["video_id"])
                .sort_values(by=["published_epoch", "video_id"])
                .reset_index(drop=True)
            )
        channels_df = pd.concat(channel_parts, ignore_index=True) if channel_parts else pd.DataFrame()
        if not channels_df.empty:
            channels_df = channels_df.drop_duplicates(subset=["channel_id"]).reset_index(drop=True)

    if not videos_df.empty:
        videos_df["published_at"] = pd.to_datetime(videos_df["published_at"], format="ISO8601", utc=True)

    T0QuarantineValidator.validate_videos(videos_df)
    T0QuarantineValidator.validate_channels(channels_df)

    # Map channel -> registry brand & target_markets
    title_to_cfg = {
        str(c.get("channel_title", "")).strip().lower(): c for c in channels_cfg
    }
    id_to_cfg = {
        str(c["channel_id"]): c for c in channels_cfg if c.get("channel_id")
    }
    cid_to_reg_title: dict[str, str] = {}
    if not channels_df.empty and "channel_id" in channels_df.columns and "channel_title" in channels_df.columns:
        for ch_row in channels_df.to_dict(orient="records"):
            cid_to_reg_title[str(ch_row.get("channel_id") or "")] = str(ch_row.get("channel_title") or "")

    existing_ctx: dict[str, dict[str, Any]] = {}
    if context_path.exists():
        try:
            existing_ctx = json.loads(context_path.read_text(encoding="utf-8"))
        except Exception:
            existing_ctx = {}

    yt_bronze_rows: list[dict[str, Any]] = []
    ctx_updates: dict[str, dict[str, Any]] = {}
    snap_iso = datetime.now(timezone.utc).isoformat()

    for _, vrow in videos_df.iterrows():
        vid = str(vrow["video_id"])
        cid = str(vrow["channel_id"])
        ctitle = str(vrow.get("channel_title") or "")
        cfg = (
            id_to_cfg.get(cid)
            or title_to_cfg.get(cid_to_reg_title.get(cid, "").strip().lower())
            or title_to_cfg.get(ctitle.strip().lower())
            or {}
        )
        brand = (
            canonicalize_brand_id(str(cfg.get("brand_id") or ctitle))
            or canonicalize_brand_id(ctitle.split()[0] if ctitle else "")
            or ctitle
            or "BMW"
        )
        markets = [normalize_country_iso(m) for m in (cfg.get("target_markets") or [cfg.get("country") or "DE"])]

        platform_url = f"https://www.youtube.com/watch?v={vid}"
        asset_id = compute_asset_id(platform_url)
        title = str(vrow.get("title") or "")
        desc = str(vrow.get("description") or "")
        ad_copy = f"{title} — {desc}".strip(" —")

        rel_uri, ar, phash, is_fallback = stage_youtube_thumbnail(
            asset_id,
            vid,
            media_dir,
            brand=brand,
            title=title,
            skip_thumbnails=skip_thumbnails,
            refresh=refresh_cache,
            existing_context=existing_ctx.get(asset_id),
        )

        pub_dt = pd.to_datetime(vrow["published_at"], utc=True).date()
        wk_date = iso_week_start(pub_dt)
        views = max(1000, int(vrow.get("target_views_7d") or 0))
        impr_per_mkt = max(500, int(round(views / max(1, len(markets)))))
        reach_per_mkt = int(round(impr_per_mkt / 1.25))
        spend_eur = round((impr_per_mkt / 1000.0) * 8.5, 2)
        dur_sec = float(vrow.get("duration_seconds") or 0.0)
        is_short = bool(vrow.get("is_short", False))

        for iso in markets:
            yt_bronze_rows.append(
                {
                    "occurrence_id": f"yt_{vid}_{iso}_{wk_date.isoformat()}",
                    "event_date": wk_date.isoformat(),
                    "country_raw": iso,
                    "brand_raw": brand,
                    "candidate_brand_ids": [brand],
                    "asset_id": asset_id,
                    "phash": phash,
                    "media_type": "video",
                    "media_uri": rel_uri,
                    "aspect_ratio": "9:16" if is_short else ar,
                    "duration_sec": dur_sec,
                    "source_connector": "youtube_organic",
                    "channel_group": "youtube_paid",
                    "publisher_name": "YouTube",
                    "campaign_id": f"yt_oem_{vid}",
                    "raw_impressions": impr_per_mkt,
                    "raw_reach_est": reach_per_mkt,
                    "raw_eu_total_reach": None,
                    "snapshot_ts": snap_iso,
                    "is_weekly_interpolated": False,
                    "raw_spend_local": spend_eur,
                    "currency": "EUR",
                    "is_spend_modeled": True,
                }
            )
        ctx_updates[asset_id] = {
            "ad_copy": ad_copy,
            "channel_group": "youtube_paid",
            "platform_url": platform_url,
            "page_name": ctitle or brand,
            "is_fallback_card": is_fallback,
        }

    # Atomic single Bronze merge: paid_occurrences.parquet + youtube_paid rows -> bronze/ad_occurrences.parquet
    frames: list[pd.DataFrame] = []
    paid_path = raw_cache / "paid_occurrences.parquet"
    if paid_path.exists():
        paid_df = pd.read_parquet(paid_path)
        if not paid_df.empty:
            frames.append(paid_df)
    yt_df = pd.DataFrame(yt_bronze_rows)
    if not yt_df.empty:
        frames.append(yt_df)

    if frames:
        merged_df = pd.concat(frames, ignore_index=True)
        merged_df = (
            merged_df.sort_values("snapshot_ts", ascending=False)
            .drop_duplicates(subset=["occurrence_id"])
            .reset_index(drop=True)
        )
    else:
        merged_df = yt_df

    bronze_out = bronze_dir / "ad_occurrences.parquet"
    _atomic_write_parquet(merged_df, bronze_out)
    _merge_asset_context(context_path, ctx_updates)

    # T0 scoring & PSI drift export
    feat_df = _build_t0_features(videos_df)
    probs, alert_thresh, X_all, feature_names = _score_videos(feat_df)
    drift_report = _compute_drift_summary(feat_df, X_all, feature_names)
    exported = export_gold_velocity_artifacts(
        feat_df,
        probs,
        alert_threshold=alert_thresh,
        drift_report=drift_report,
        output_dir=gold_vel_dir,
    )

    return {
        "status": "SUCCESS",
        "youtube_videos": int(len(videos_df)),
        "youtube_bronze_rows": int(len(yt_df)),
        "merged_bronze_rows": int(len(merged_df)),
        "bronze_path": str(bronze_out),
        "velocity_scores_path": str(exported["velocity_scores_path"]),
        "drift_report_path": str(exported["drift_report_path"]),
    }


def _load_env_defaults() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    workspace_root = Path(__file__).resolve().parents[2]
    repo_root = Path(__file__).resolve().parents[1]
    for candidate in (workspace_root / ".env", repo_root / ".env"):
        if candidate.exists():
            load_dotenv(dotenv_path=candidate, override=False)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    _load_env_defaults()
    parser = argparse.ArgumentParser(description="Export EU Auto YouTube velocity & merge Bronze occurrences")
    parser.add_argument(
        "--lakehouse-dir",
        default=str(Path(__file__).resolve().parents[2] / "data" / "real_eu_auto_lakehouse"),
    )
    parser.add_argument(
        "--registry",
        default=str(Path(__file__).resolve().parents[1] / "configs" / "eu_auto_channels_registry.yaml"),
    )
    parser.add_argument("--max-videos-per-channel", type=int, default=15)
    parser.add_argument("--brands", default=None, help="Comma-separated OEM brands (e.g. BMW)")
    parser.add_argument("--refresh-cache", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-thumbnails", action="store_true")
    args = parser.parse_args()

    brands_list = [b.strip() for b in args.brands.split(",") if b.strip()] if args.brands else None
    res = run_export(
        lakehouse_dir=args.lakehouse_dir,
        registry_path=args.registry,
        max_videos_per_channel=args.max_videos_per_channel,
        brands=brands_list,
        refresh_cache=args.refresh_cache,
        dry_run=args.dry_run,
        skip_thumbnails=args.skip_thumbnails,
    )
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
