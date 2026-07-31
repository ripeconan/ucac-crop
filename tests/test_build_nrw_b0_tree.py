from scripts.build_nrw_b0_tree import official_group


def test_visually_verified_lwk_heading_boundaries():
    assert official_group(115) == "Getreide"
    assert official_group(210) == "Eiweisspflanzen"
    assert official_group(311) == "Oelsaaten"
    assert official_group(411) == "Ackerfutter"
    assert official_group(459) == "Dauergruenland"
    assert official_group(602) == "Hackfruechte"
    assert official_group(613) == "Gemuese"
    assert official_group(802) == "Energiepflanzen"
    assert official_group(822) == "Dauerkulturen"
    assert official_group(956) == "Sonstige_Flaechen"


def test_legacy_54_is_not_fabricated_into_an_official_group():
    assert official_group(54) is None
