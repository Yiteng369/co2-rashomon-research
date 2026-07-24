from __future__ import annotations

from pathlib import Path

from co2_rashomon.station_screening import ScreeningSpec, audit_icos_file


def test_hourly_source_is_reported_not_resampled(tmp_path: Path) -> None:
    source = tmp_path / "station.txt"
    source.write_text(
        "\n".join(
            [
                "# STATION CODE: TST",
                "# TIME INTERVAL: hourly",
                "#Site;SamplingHeight;Year;Month;Day;Hour;Minute;co2;Flag",
                "TST;10;2020;01;01;00;00;400.0;O",
                "TST;10;2020;01;01;01;00;-999.99;N",
                "TST;10;2020;01;02;00;00;401.0;U",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    audit = audit_icos_file(
        ScreeningSpec(
            path=source,
            station_code_column="Site",
            timestamp_components=("Year", "Month", "Day", "Hour", "Minute"),
            co2_column="co2",
            quality_column="Flag",
            accepted_quality_values=("O",),
            intake_height_column="SamplingHeight",
            missing_sentinels=(-999.99,),
        )
    )
    assert audit["source_time_interval"] == "hourly"
    assert audit["total_row_count"] == 3
    assert audit["valid_co2_row_count"] == 2
    assert audit["qc_valid_co2_row_count"] == 1
    assert audit["duplicate_date_count"] == 0
    assert audit["duplicate_calendar_date_row_count"] == 1
    assert not audit["daily_pipeline_eligible_without_resampling"]
    assert audit["unaccepted_nonmissing_quality_flags"] == ["U"]
