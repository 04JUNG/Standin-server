import unittest
from unittest.mock import patch
from fastapi import HTTPException
from api import refine_release
class StagingContracts(unittest.TestCase):
    def test_proxy_off_never_calls_worker(self):
        with patch.dict('os.environ',{'REFINE_RELEASE_ENABLED':'0','REFINE_RELEASE_WORKER_URL':'http://127.0.0.1:8002'}),patch.object(refine_release.httpx,'request') as request:
            with self.assertRaises(HTTPException) as caught:refine_release.ready()
            self.assertEqual(caught.exception.status_code,503);request.assert_not_called()
