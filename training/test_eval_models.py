"""Tests for eval_models.py's detection rules (no models needed): python -m unittest test_eval_models"""
import unittest

from eval_models import heard_speech, speech_frames, wake_times


class WakeTimes(unittest.TestCase):
    # Same cases as melody-app core WakeDetectorTest, so the script and the phone agree.
    def test_needs_the_window_average_above_the_cutoff(self):
        # stride 3, settle 6 frames = 2 inferences; then 5 high ones wake at the 7th inference.
        self.assertEqual(wake_times([255] * 7 + [0, 0], 3, 0.97, settle_frames=6), [21])

    def test_one_spike_is_not_a_wake(self):
        self.assertEqual(wake_times([0, 0, 255] + [0] * 10, 3, 0.97, settle_frames=6), [])

    def test_settles_again_after_a_wake(self):
        self.assertEqual(len(wake_times([255] * 20, 3, 0.97, settle_frames=6)), 2)

    def test_threshold_uses_whole_uint8_steps(self):
        # 0.99 -> 252 per output, so 253 x 5 passes and 252 x 5 does not.
        self.assertEqual(wake_times([253] * 5, 2, 0.99, settle_frames=0), [10])
        self.assertEqual(wake_times([252] * 5, 2, 0.99, settle_frames=0), [])


class Speech(unittest.TestCase):
    # Same cases as melody-app core SpeechGateTest.
    def test_window_average_over_half(self):
        self.assertEqual(speech_frames([160] * 3, 3), [])
        self.assertEqual(speech_frames([160] * 4, 3), [12])

    def test_a_blip_is_not_speech(self):
        self.assertEqual(speech_frames([255] + [0] * 10, 3), [])

    def test_look_back(self):
        s = speech_frames([255] * 5 + [0] * 30, 3)  # passes at inferences 3..7 -> frames 9..21
        self.assertEqual(s[-1], 21)
        self.assertTrue(heard_speech(s, 21 + 100))
        self.assertFalse(heard_speech(s, 21 + 101))
        self.assertFalse(heard_speech(s, 8))


if __name__ == "__main__":
    unittest.main()
