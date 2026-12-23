import unittest

from gvs5h_router import tailscale


def peer(name, os="linux", user=1, online=True, tags=None, ip="100.64.0.2", **kw):
    return {"HostName": name, "DNSName": f"{name}.example.ts.net.", "OS": os, "UserID": user, "Online": online,
            "Tags": tags, "TailscaleIPs": [ip, "fd7a::1"], **kw}


STATUS = {"BackendState": "Running", "Self": {"UserID": 1, "TailscaleIPs": ["fd7a::9", "100.64.0.1"]}, "Peer": {
    str(i): p for i, p in enumerate([
        peer("gaming-pc", "windows"), peer("mac", "macOS"), peer("phone", "iOS"), peer("nas", tags=["tag:media"]),
        peer("asleep", online=False), peer("someones-pc", user=2), peer("work-laptop", "macOS", ip="100.64.0.7")])}}


class TailscaleTest(unittest.TestCase):
    def test_only_own_online_untagged_computers(self):
        names = [p.name for p in tailscale.scannable(tailscale.peers(STATUS), ["work-laptop"])]
        self.assertEqual(names, ["gaming-pc", "mac"])

    def test_never_list_matches_name_host_and_ip(self):
        p = tailscale.find_peer(tailscale.peers(STATUS), "100.64.0.7")
        for entry in ("work-laptop", "Work-Laptop", "work-laptop.example.ts.net", "100.64.0.7"):
            self.assertTrue(tailscale.is_blocked(p, [entry]), entry)
        self.assertTrue(tailscale.is_blocked("work-laptop.local", ["work-laptop"]))
        self.assertFalse(tailscale.is_blocked("10.0.0.5", ["10"]))

    def test_own_ip_is_ipv4(self):
        self.assertEqual(tailscale.own_ip(STATUS), "100.64.0.1")

    def test_missing_tailscale(self):
        self.assertEqual((tailscale.peers(None), tailscale.own_ip(None)), ([], None))
