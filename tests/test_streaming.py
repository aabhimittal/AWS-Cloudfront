"""
Tests for the adaptive-bitrate streaming layer: models, manifests, ABR
algorithms, the bandwidth estimator, and the playback session's QoE.
"""

from cdn import CDNCluster, EdgeSpec, GeoPoint, OriginServer
from cdn.streaming import (
    STANDARD_LADDER,
    BandwidthEstimator,
    BufferBasedABR,
    HybridABR,
    StreamingSession,
    ThroughputABR,
    make_abr,
    make_title,
    master_playlist,
    media_playlist,
)

NYC = GeoPoint(40.71, -74.01)


# --- models -----------------------------------------------------------------


def test_segment_size_from_bitrate():
    r = STANDARD_LADDER[4]  # 1080p @ 5 Mbps
    # 5 Mbps * 4 s / 8 = 2.5 MB
    assert r.segment_size_bytes(4.0) == 2_500_000


def test_stream_segment_count_and_enumeration():
    title = make_title("t", duration_s=40.0, segment_duration_s=4.0)
    assert title.num_segments == 10
    # all_segments = renditions × segments
    assert len(title.all_segments()) == 10 * len(title.renditions)


def test_publish_to_origin_includes_manifest_and_segments():
    origin = OriginServer("o", GeoPoint(0, 0))
    title = make_title("show", duration_s=20.0)
    title.publish_to(origin)
    ids = origin.catalogue_ids()
    assert f"{title.title_id}/master.m3u8" in ids
    # A specific segment id should be resolvable.
    assert any(cid.endswith("/seg0000") for cid in ids)


# --- manifests --------------------------------------------------------------


def test_master_playlist_lists_every_rendition():
    title = make_title("show", duration_s=8.0)
    text = master_playlist(title)
    assert text.startswith("#EXTM3U")
    # One STREAM-INF line per rendition, with its bandwidth.
    assert text.count("#EXT-X-STREAM-INF") == len(title.renditions)
    for r in title.renditions:
        assert f"BANDWIDTH={r.bitrate_bps}" in text


def test_media_playlist_has_one_extinf_per_segment():
    title = make_title("show", duration_s=20.0)  # 5 segments
    text = media_playlist(title, title.renditions[0])
    assert text.count("#EXTINF") == title.num_segments
    assert text.strip().endswith("#EXT-X-ENDLIST")


# --- ABR --------------------------------------------------------------------


def test_throughput_abr_picks_under_bandwidth():
    abr = ThroughputABR(safety_factor=1.0)
    ladder = STANDARD_LADDER
    # 3 Mbps budget → highest rendition ≤ 3 Mbps is 720p (2.8 Mbps).
    chosen = abr.select(ladder, 3_000_000, buffer_seconds=20, segment_duration_s=4)
    assert chosen.name == "720p"


def test_throughput_abr_cold_start_is_lowest():
    abr = ThroughputABR()
    chosen = abr.select(STANDARD_LADDER, 0.0, 0.0, 4)
    assert chosen.bitrate_bps == min(r.bitrate_bps for r in STANDARD_LADDER)


def test_buffer_abr_low_buffer_low_quality_high_buffer_high():
    abr = BufferBasedABR(reservoir_s=10, cushion_s=40)
    low = abr.select(STANDARD_LADDER, 0.0, buffer_seconds=5, segment_duration_s=4)
    high = abr.select(STANDARD_LADDER, 0.0, buffer_seconds=60, segment_duration_s=4)
    assert low.bitrate_bps == min(r.bitrate_bps for r in STANDARD_LADDER)
    assert high.bitrate_bps == max(r.bitrate_bps for r in STANDARD_LADDER)


def test_hybrid_abr_panics_on_low_buffer():
    abr = HybridABR(panic_buffer_s=6.0)
    # Even with a huge bandwidth estimate, a near-empty buffer clamps to lowest.
    chosen = abr.select(STANDARD_LADDER, 100_000_000, buffer_seconds=2, segment_duration_s=4)
    assert chosen.bitrate_bps == min(r.bitrate_bps for r in STANDARD_LADDER)


def test_bandwidth_estimator_tracks_and_is_conservative():
    est = BandwidthEstimator(smoothing=0.5)
    assert est.estimate_bps == 0.0  # no samples yet
    est.update(10_000_000)
    est.update(2_000_000)  # a sudden drop
    # Conservative estimator should respect the recent low sample.
    assert est.estimate_bps <= 10_000_000


# --- session / QoE ----------------------------------------------------------


def _one_edge_cluster(origin):
    return CDNCluster.build(
        origin,
        [EdgeSpec("edge-nyc", "us-east", NYC, 1_500_000_000, "W_TINY_LFU")],
        candidate_pool=1,
    )


def test_session_plays_all_segments():
    origin = OriginServer("o", GeoPoint(39, -77))
    title = make_title("show", duration_s=40.0)
    title.publish_to(origin)
    cluster = _one_edge_cluster(origin)
    report = StreamingSession(cluster, NYC, title, make_abr("hybrid"),
                              client_link=10_000_000).play()
    assert report.segments_played == title.num_segments
    assert report.avg_bitrate_bps > 0


def test_warm_cache_raises_edge_hit_ratio():
    origin = OriginServer("o", GeoPoint(39, -77))
    title = make_title("show", duration_s=60.0)
    title.publish_to(origin)
    cluster = _one_edge_cluster(origin)
    # First play is cold (all misses); replays with the same ABR/link reuse the
    # cached segments, so edge-hit ratio must rise.
    cold = StreamingSession(cluster, NYC, title, make_abr("throughput"),
                            client_link=8_000_000).play()
    warm = StreamingSession(cluster, NYC, title, make_abr("throughput"),
                            client_link=8_000_000).play()
    assert cold.edge_hit_ratio == 0.0
    assert warm.edge_hit_ratio > cold.edge_hit_ratio


def test_severely_constrained_link_causes_rebuffering():
    origin = OriginServer("o", GeoPoint(39, -77))
    # A high-bitrate-only title on a tiny link should stall.
    title = make_title("show", duration_s=60.0)
    title.publish_to(origin)
    cluster = _one_edge_cluster(origin)
    # 300 kbps link, but force the highest rendition via a naive always-max ABR.
    from cdn.streaming.abr import ABRAlgorithm

    class AlwaysMax(ABRAlgorithm):
        name = "max"
        def select(self, ladder, bw, buf, dur):
            return max(ladder, key=lambda r: r.bitrate_bps)

    report = StreamingSession(cluster, NYC, title, AlwaysMax(),
                              client_link=300_000, startup_buffer_target_s=4.0).play()
    assert report.rebuffer_time_s > 0


def test_make_abr_variants_and_unknown():
    assert isinstance(make_abr("throughput"), ThroughputABR)
    assert isinstance(make_abr("buffer"), BufferBasedABR)
    assert isinstance(make_abr("hybrid"), HybridABR)
    try:
        make_abr("nope")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for unknown ABR")
