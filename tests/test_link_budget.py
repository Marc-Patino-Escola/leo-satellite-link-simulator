import pytest
from src.link_budget import (
    free_space_path_loss_db,
    carrier_to_noise_density_dbhz,
    eb_n0_db,
    link_margin_db,
)


def test_fspl_reference_values():
    """Valida FSPL en 2.2 GHz frente a valores calculados a mano."""
    # A 550 km y 2.2 GHz -> ~154.10 dB
    assert free_space_path_loss_db(550.0, 2.2e9) == pytest.approx(154.10, abs=0.05)
    # A 1500 km y 2.2 GHz -> ~162.82 dB
    assert free_space_path_loss_db(1500.0, 2.2e9) == pytest.approx(162.82, abs=0.05)


def test_c_n0_and_eb_n0_chain():
    """Valida la cadena completa EIRP -> C/N0 -> Eb/N0 -> Margen."""
    fspl = 160.0
    c_n0 = carrier_to_noise_density_dbhz(fspl, eirp_dbw=10.0, gt_db_k=-5.0)
    # 10 - 160 - 5 + 228.60 = 73.60 dB-Hz
    assert c_n0 == pytest.approx(73.60, abs=0.05)

    eb_n0 = eb_n0_db(c_n0, bitrate_bps=1e6)
    # 73.60 - 60.0 = 13.60 dB
    assert eb_n0 == pytest.approx(13.60, abs=0.05)

    margin = link_margin_db(eb_n0, req_eb_n0_db=9.6)
    assert margin == pytest.approx(4.0, abs=0.05)