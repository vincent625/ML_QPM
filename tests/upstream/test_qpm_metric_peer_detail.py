import math
import unittest
from html.parser import HTMLParser

import numpy as np

from qpm_metric_peer_detail import QUANTILES, peer_key, valid_peer_detail
from qpm_v30_metrics import _result, metrics_html


class Markup(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.elements = []
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        self.elements.append((tag, dict(attrs)))

    def css(self, tag, name):
        return [a for t, a in self.elements if t == tag and name in a.get("class", "").split()]


def sample(feature="plugin.rawtrace.image.entropy.std", target=1, values=range(2, 12),
           mode="same instrument, same lane", instruments=("A",), flag="below range"):
    vs = list(map(float, values))
    return {"rank":1, "plugin":"RawTrace", "label":"Image-entropy spread", "unit":"bits",
            "feature":feature, "family":"rawtrace", "source_note":"Rendered-image descriptor.",
            "geometry_proxy":False, "peer_values":vs, "target":float(target), "flag":flag,
            "status":"compared", "reference_mode":mode, "peer_runs":len(vs),
            "peer_run_ids":[str(i) for i in range(len(vs))],
            "peer_instruments":len(instruments), "peer_instrument_ids":list(instruments),
            "importance_reads":1.2e6, "direction_for_lower_reads":"opposes grouped-model sign",
            **{k:float(np.quantile(vs,p)) for k,p in QUANTILES}}


def render(*rows):
    return metrics_html(_result(list(rows), {}, "obs"))


class PeerDetailTests(unittest.TestCase):
    def test_readable_native_link_exact_plot_and_return(self):
        r=sample(); key="metric-peer-plugin-rawtrace-image-entropy-std"
        html=render(r); m=Markup(html)
        self.assertEqual(peer_key(r["feature"]),key)
        self.assertEqual(m.css("a","metric-peer-link")[0]["href"],"#"+key)
        self.assertEqual(m.css("section","metric-peer-detail")[0]["id"],key)
        self.assertEqual(m.css("a","metric-peer-back")[0]["href"],"#"+key+"-row")
        self.assertTrue(any(t=="tr" and a.get("id")==key+"-row" for t,a in m.elements))
        self.assertEqual(sorted(float(a["data-value"]) for a in m.css("circle","metric-peer-point")),r["peer_values"])
        self.assertEqual(float(m.css("path","metric-peer-target")[0]["data-value"]),r["target"])
        self.assertEqual({a["data-stat"]:float(a["data-value"]) for _,a in m.elements if "data-stat" in a},
                         {k:r[k] for k,_ in QUANTILES})
        for pattern in ("10 prior good physical runs · 1 instrument", "1.45 bits below", "0 of 10", "not a confirmed cause",
                        "opposes grouped-model sign", "tabindex=\"-1\"", "role=\"img\"", ":target{display:block}"):
            self.assertIn(pattern, html)
        self.assertNotIn("<script",html)

    def test_target_can_be_outside_interval_but_inside_observed_peers(self):
        r=sample(target=.5, values=[0]+list(range(20, 39)))
        h=render(r)
        self.assertIn("1 of 20 earlier good runs measured at or below this target.",h)
        dots=[float(x["cx"]) for x in Markup(h).css("circle","metric-peer-point")]
        target=Markup(h).css("path","metric-peer-target")[0]
        self.assertLess(min(dots),float(target["d"].split()[1]))

    def test_high_same_or_cross_range_arbitrary_units_and_escaping(self):
        r=sample(feature="plugin.autocal.image.gradient_x.mean",flag="above range",target=42,
                 mode="other instruments", instruments=("a","b"))
        r.update(unit="unit <A>",label="A & B")
        h=render(r)
        self.assertIn("10 prior good physical runs · 2 instruments · other instruments",h)
        self.assertIn("at or above this target",h)
        self.assertIn("A &amp; B",h); self.assertNotIn("unit <A>",h)
        self.assertIn("unit &lt;A&gt;",h)
        self.assertIn('href="#metric-peer-plugin-autocal-image-gradient-x-mean"',h)

    def test_no_drilldown_for_in_range_unresolved_or_missing(self):
        inside=sample(target=6,flag="within range")
        missing=sample(); missing.update(target=None, status="target not measured", flag="unresolved")
        h=render(inside,missing)
        self.assertIn("No out-of-range metric among the measured comparisons",h)
        self.assertNotIn("metric-peer-link",h); self.assertNotIn("metric-peer-detail",h)
        self.assertNotIn("No out-of-range metric among the measured comparisons", render(missing))
        self.assertIn("target not measured",render(missing))

    def test_frozen_record_validation_prevents_misleading_plot(self):
        for changed in ({"peer_runs":33},{"peer_values":[]},{"q05":7},{"peer_values":[0.1,math.nan]+[5]*8},
                        {"peer_run_ids":["duplicate"]*10},{"target":math.inf},{"peer_instruments":3},
                        {"reference_mode":"other instruments"}):
            with self.subTest(changed=changed):
                r={**sample(),**changed}
                self.assertFalse(valid_peer_detail(r))
                h=render(r)
                self.assertIn("Peer detail unavailable",h)
                self.assertNotIn("metric-peer-link",h)

    def test_flat_peers_and_many_peers_all_appear_without_artificial_spread(self):
        r=sample(values=[4]*120,target=100,flag="above range")
        m=Markup(render(r))
        dots=m.css("circle","metric-peer-point")
        self.assertEqual(len(dots),120)
        self.assertEqual(len({d["cx"] for d in dots}),1)
        self.assertEqual({float(a["data-value"]) for _,a in m.elements if "data-stat" in a},{4.})

    def test_result_table_has_only_one_detail_per_outside_feature(self):
        a=sample()
        b=sample(feature="plugin.autocal.image.gradient_x.mean",target=29,flag="above range")
        c=sample(feature="plugin.rawtrace.image.pixel_mean.std",target=3,flag="within range")
        m=Markup(render(a,b,c))
        self.assertEqual(len(m.css("a","metric-peer-link")),2)
        ids=[x.get("id") for _,x in m.elements if x.get("id")]
        self.assertEqual(len(set(ids)),len(ids))


if __name__=="__main__":
    unittest.main()
