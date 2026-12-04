"""
   Copyright 2026 InfAI (CC SES)

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
"""

import datetime
import logging
import unittest
from unittest import mock

from operator_lib.util import Correction

import main

T = datetime.datetime(2026, 3, 31, 12, 0, tzinfo=datetime.timezone.utc)
WEATHER = {"instant_air_temperature": 5.0, "instant_relative_humidity": 50.0,
           "instant_ultraviolet_index_clear_sky": 1.0, "1_hours_precipitation_amount": 0.0,
           "instant_cloud_area_fraction": 10.0, "weather_time": "2026-03-31T12:00:00Z",
           "forecasted_for": "2026-03-31T13:00:00Z"}
POWER = {"energy_time": "2026-03-31T12:00:00Z", "energy": 100.0}


class TestCorrection(unittest.TestCase):
    def setUp(self):
        self.operator = main.Operator()

    def test_a_correction_changes_nothing_and_sends_nothing(self):
        for selector, data in (("weather_func", WEATHER), ("power_func", POWER)):
            with self.subTest(selector=selector):
                ret = self.operator.correct(data, selector, "dev-1", T,
                                            Correction(previous=data, source="meter-extractor/jobs/1"))
                self.assertIsNone(ret)

    def test_a_deletion_is_ignored(self):
        ret = self.operator.correct(None, "power_func", "dev-1", T, Correction(deletion=True))
        self.assertIsNone(ret)

    def test_the_ignored_correction_is_logged_with_its_source(self):
        with mock.patch.object(main.logger, "info") as info:
            self.operator.correct(POWER, "power_func", "dev-1", T, Correction(source="meter-extractor/jobs/7"))
        info.assert_called_once()
        self.assertIn("meter-extractor/jobs/7", info.call_args.args[0])
        self.assertIn("dev-1", info.call_args.args[0])


if __name__ == '__main__':
    unittest.main()
