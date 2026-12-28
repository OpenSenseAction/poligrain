import tempfile
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import numpy.testing as npt
import pytest
import xarray as xr

import poligrain as plg


def test_download_data_file():
    BASE_URL = "https://github.com/cchwala/opensense_example_data"
    VERSION = "main"

    fn = "openmrg_municp_gauge_5min_2h.nc"
    url = f"{BASE_URL}/raw/{VERSION}/OpenMRG/{fn}"
    data_dir = "example_data"

    with tempfile.TemporaryDirectory() as tmp_dir_name:
        data_dir_in_tmp_dir = Path(tmp_dir_name) / data_dir

        # test download with specific local file name
        plg.example_data.download_data_file(
            url=url,
            local_file_name="some_file_name.nc",
            local_path=data_dir_in_tmp_dir,
            print_output=True,
        )
        ds_gauges = xr.open_dataset(Path(data_dir_in_tmp_dir) / "some_file_name.nc")

        npt.assert_almost_equal(
            ds_gauges.lon.data[:3],
            np.array([11.943145, 12.035572, 12.073303]),
            decimal=5,
        )
        npt.assert_almost_equal(
            ds_gauges.station_id.data[:3],
            np.array([0, 1, 2]),
            decimal=5,
        )

        # call download without specifying local file name and check that
        # file gets correct filename which is the last part of the URL
        # which is `fn` since we build it like that above.
        return_code = plg.example_data.download_data_file(
            url=url,
        )
        assert Path(fn).exists()

        # download again to the same local target, which should not do anything and
        # then return None
        return_code = plg.example_data.download_data_file(
            url=url,
        )
        assert return_code is None

        # close file, because otherwise CI on Windows fails when trying to delete dir
        ds_gauges.close()


def test_load_openmrg_5min_2h():
    # We download the data and just check a little bit of the data. Here
    # we do not yet check that data format conventions are correct.
    with tempfile.TemporaryDirectory() as tmp_dir_name:
        (
            ds_rad,
            ds_cmls,
            ds_gauges_municp,
            ds_gauge_smhi,
        ) = plg.example_data.load_openmrg(data_dir=tmp_dir_name, subset="5min_2h")

        # Check radar data
        npt.assert_almost_equal(
            ds_rad.rainfall_amount.data[10, 20:22, 15:18],
            np.array(
                [
                    [0.03038611, 0.02556672, 0.02556672],
                    [0.04546478, 0.03409377, 0.04292152],
                ]
            ),
            decimal=5,
        )

        # Check CML data
        npt.assert_almost_equal(
            ds_cmls.isel(cml_id=42).R.data[11:14],
            np.array([0.58149174, 0.43223663, 0.33730422]),
            decimal=5,
        )

        # Check content of muncip gauge data
        npt.assert_almost_equal(
            ds_gauges_municp.lon.data[:3], np.array([11.943145, 12.035572, 12.073303])
        )
        npt.assert_almost_equal(
            ds_gauges_municp.station_id.data[:3], np.array([0, 1, 2])
        )

        # Check data from SMHI gauge
        npt.assert_almost_equal(
            ds_gauge_smhi.rainfall_amount.isel(station_id=0).data[11:14],
            np.array([0.63333333, 0.63333333, 0.53333333]),
            decimal=5,
        )

        # close file, because otherwise CI on Windows fails when trying to delete dir
        ds_rad.close()
        ds_cmls.close()
        ds_gauges_municp.close()
        ds_gauge_smhi.close()


def test_load_openrainer():
    # We download the data and just check a little bit of the data. Here
    # we do not yet check that data format conventions are correct.
    with tempfile.TemporaryDirectory() as tmp_dir_name:
        (
            ds_rad,
            ds_cmls,
            ds_gauges,
        ) = plg.example_data.load_openrainer(data_dir=tmp_dir_name, subset="8d")

        # Check radar data
        npt.assert_almost_equal(
            ds_rad.R.sum(dim="time").data[120:122, 115:118],
            np.array([[41.74, 43.84, 45.77], [41.43, 45.61, 47.68]]),
            decimal=5,
        )

        # Check CML data
        npt.assert_almost_equal(
            ds_cmls.isel(cml_id=42, sublink_id=1).rsl.data[11:16],
            np.array([-55.0, -54.8, -54.2, -54.8, -54.2]),
            decimal=5,
        )

        # Check content of muncip gauge data
        npt.assert_almost_equal(
            ds_gauges.isel(id=10).rainfall_amount.sum(dim="time"),
            np.array(50.4),
            decimal=5,
        )
        npt.assert_almost_equal(
            ds_gauges.lon.data[:3], np.array([10.2258301, 11.4945698, 11.3415499])
        )

        # close file, because otherwise CI on Windows fails when trying to delete dir
        ds_rad.close()
        ds_cmls.close()
        ds_gauges.close()


def test_load_ams_pws():
    # We download the data and just check a little bit of the data. Here
    # we do not yet check that data format conventions are correct.
    with tempfile.TemporaryDirectory() as tmp_dir_name:
        (
            ds_pws,
            ds_gauges,
        ) = plg.example_data.load_ams_pws(data_dir=tmp_dir_name, subset="full_period")

        # Check pws data
        npt.assert_almost_equal(
            ds_pws.rainfall.isel(time=range(20000, 21000)).sum(dim="time").data[0:3],
            np.array([0.202, 0.0, 0.2]),
            decimal=5,
        )

        npt.assert_almost_equal(ds_pws.lon.data[:2], np.array([4.670664, 4.67494]))

        # Check gauge data
        npt.assert_almost_equal(
            ds_gauges.lon.isel(id=range(3, 5)).lon.data,
            np.array([4.9773763, 4.87422293]),
            decimal=5,
        )

        # close file, because otherwise CI on Windows fails when trying to delete dir
        ds_pws.close()
        ds_gauges.close()


def test_load_openmesh():
    # We download the data and just check a little bit of the data. Here
    # we do not yet check that data format conventions are correct.
    with tempfile.TemporaryDirectory() as tmp_dir_name:
        (
            ds_cmls,
            ds_pws,
            ds_asos,
        ) = plg.example_data.load_openmesh(data_dir=tmp_dir_name, subset="20d")

        # Check CML data
        npt.assert_almost_equal(
            ds_cmls.site_0_lon.data[:3],
            np.array([-73.93975, -74.004845, -73.95414], dtype=np.float32),
            decimal=4,
        )

        # Check PWS data
        npt.assert_almost_equal(
            ds_pws.lon.data[:3],
            np.array([-73.94, -73.963, -73.918]),
            decimal=3,
        )

        # Check ASOS data (lon is NaN, check station IDs and temperature)
        assert list(ds_asos.id.data) == ["JFK", "EWR", "LGA", "NYC"]
        npt.assert_almost_equal(
            ds_asos.temperature.data[0, :3],
            np.array([6.11111111, 6.66666667, 6.66666667]),
            decimal=5,
        )

        # close file, because otherwise CI on Windows fails when trying to delete dir
        ds_cmls.close()
        ds_pws.close()
        ds_asos.close()


@pytest.mark.parametrize(
    "failure",
    [
        urllib.error.HTTPError("https://example.org", 503, "Busy", {}, None),
        urllib.error.URLError(TimeoutError()),
        TimeoutError(),
    ],
)
def test_retry_download(monkeypatch, tmp_path, failure):
    attempts = []
    delays = []
    headers = {}

    def retrieve(url, target):
        attempts.append(url)
        target.write_bytes(b"partial")
        if len(attempts) == 1:
            raise failure
        target.write_bytes(b"complete")
        return target, headers

    monkeypatch.setattr(urllib.request, "urlretrieve", retrieve)
    monkeypatch.setattr(plg.example_data.time, "sleep", delays.append)
    url = "https://example.org/data.nc"
    result = plg.example_data.download_data_file(url, tmp_path)
    assert result == (tmp_path / "data.nc", headers)
    assert result[0].read_bytes() == b"complete"
    assert plg.example_data.download_data_file(url, tmp_path) is None
    assert attempts == [url, url]
    assert delays == [1]


@pytest.mark.parametrize(("status", "delays"), [(404, []), (503, [1, 2])])
def test_download_failure_does_not_cache(monkeypatch, tmp_path, status, delays):
    waits = []

    def retrieve(url, target):
        target.write_bytes(b"partial")
        raise urllib.error.HTTPError(url, status, "Failure", {}, None)

    monkeypatch.setattr(urllib.request, "urlretrieve", retrieve)
    monkeypatch.setattr(plg.example_data.time, "sleep", waits.append)
    with pytest.raises(urllib.error.HTTPError) as caught:
        plg.example_data.download_data_file("https://example.org/data.nc", tmp_path)
    assert caught.value.code == status
    assert waits == delays
    assert not list(tmp_path.iterdir())
