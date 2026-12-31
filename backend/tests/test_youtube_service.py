import os
import unittest
from unittest.mock import patch

from app.services.youtube import _parse_iso_duration, extract_video_links


class TestYouTubeDataAPI(unittest.TestCase):
    def test_parse_iso_duration(self) -> None:
        self.assertEqual(_parse_iso_duration("PT1H2M3S"), 3723.0)
        self.assertEqual(_parse_iso_duration("PT47M49S"), 2869.0)
        self.assertEqual(_parse_iso_duration("PT45S"), 45.0)
        self.assertIsNone(_parse_iso_duration(None))

    def test_single_video_uses_youtube_api_when_key_set(self) -> None:
        fake_response = {
            "items": [
                {
                    "snippet": {"title": "Intro to NLP"},
                    "contentDetails": {"duration": "PT10M5S"},
                }
            ]
        }

        with (
            patch.dict(os.environ, {"YOUTUBE_API_KEY": "test_key"}),
            patch("app.services.youtube._youtube_api_get", return_value=fake_response) as mock_get,
            patch("app.services.youtube.YoutubeDL") as mock_ydl,
        ):
            result = extract_video_links("https://youtu.be/zlUpTlaxAKI")

        mock_ydl.assert_not_called()
        mock_get.assert_called_once()
        self.assertEqual(result.source_type, "video")
        self.assertEqual(result.total_videos, 1)
        self.assertEqual(result.videos[0].video_id, "zlUpTlaxAKI")
        self.assertEqual(result.videos[0].title, "Intro to NLP")
        self.assertEqual(result.videos[0].duration, 605.0)

    def test_playlist_paginates_youtube_api(self) -> None:
        responses = [
            {"items": [{"snippet": {"title": "NLP Course"}}]},
            {
                "items": [
                    {"snippet": {"title": "Lec 1", "resourceId": {"videoId": "v1"}}},
                ],
                "nextPageToken": "page2",
            },
            {
                "items": [
                    {"snippet": {"title": "Lec 2", "resourceId": {"videoId": "v2"}}},
                ],
            },
        ]

        with (
            patch.dict(os.environ, {"YOUTUBE_API_KEY": "test_key"}),
            patch("app.services.youtube._youtube_api_get", side_effect=responses),
        ):
            result = extract_video_links("https://www.youtube.com/playlist?list=PL123")

        self.assertEqual(result.source_type, "playlist")
        self.assertEqual(result.title, "NLP Course")
        self.assertEqual(result.total_videos, 2)
        self.assertEqual([v.video_id for v in result.videos], ["v1", "v2"])
        self.assertEqual([v.position for v in result.videos], [1, 2])


if __name__ == "__main__":
    unittest.main()
