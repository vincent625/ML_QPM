"""Offline gallery of byte-preserved plugin outputs; never use a generated plot as a source image."""
from __future__ import annotations

from html import escape
from math import isclose, isfinite
from pathlib import PurePosixPath
import re


STYLE = """<style>
.plugin-metrics .metric-original-action{display:inline-block;font-weight:730;text-decoration:underline;text-underline-offset:.15em}
.plugin-metrics .metric-original-detail{display:none;scroll-margin:1rem;margin:1.25rem 0;padding:clamp(.75rem,2vw,1.5rem);border:1px solid #b5d1c8;border-top:4px solid #126f61;border-radius:8px;background:white;color:#163c37}
.plugin-metrics .metric-original-detail:target{display:block}
.metric-original-detail h3{font-size:1.38rem;line-height:1.2;margin:.15rem 0 .35rem}
.metric-original-detail .source-eyebrow{color:#25655d;font-size:.76rem;letter-spacing:.085em;text-transform:uppercase;font-weight:750}
.metric-original-detail .source-intro{margin:.3rem 0 .8rem}
.metric-original-detail .source-pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1rem;margin:.8rem 0}
.metric-original-detail .source-pair.solo{grid-template-columns:minmax(0,1fr);max-width:44rem}
.metric-original-detail .source-plate{min-width:0;margin:0;padding:.75rem;border:1px solid #b7cac5;border-radius:6px;background:#f9fcfb;overflow-wrap:anywhere}
.metric-original-detail .source-label{display:block;text-transform:uppercase;font-size:.73rem;letter-spacing:.08em;font-weight:750;color:#33645d}
.metric-original-detail .target .source-label{color:#923b1f}
.metric-original-detail .source-identity{font-size:.86rem;color:#37554d}
.metric-original-detail .source-value{display:block;margin:.25rem 0 .45rem;font-size:1.03rem;font-weight:700}
.metric-original-detail .source-frame{display:flex;align-items:center;justify-content:center;width:100%;height:clamp(12rem,24vw,23rem);background:#fff;border:1px solid #e0e7e4;box-sizing:border-box}
.metric-original-detail .source-frame img{width:100%;height:100%;object-fit:contain}
.metric-original-detail .source-frame:focus-visible,.metric-original-detail a:focus-visible{outline:3px solid #006b60;outline-offset:2px}
.metric-original-detail figcaption{margin-top:.4rem;font-size:.87rem}
.metric-original-detail code{white-space:normal;overflow-wrap:anywhere;font-size:.82rem}
.metric-original-detail summary{cursor:pointer;font-weight:650}
.metric-original-detail .source-files{border-top:1px solid #d7e2df;padding:.5rem 0;line-height:1.5}
.metric-original-detail .source-files li{overflow-wrap:anywhere}
.metric-original-detail .source-nav{display:flex;gap:.6rem 1.5rem;flex-wrap:wrap;margin:.8rem 0 0}
@media(max-width:720px){.plugin-metrics .metric-original-detail .source-pair{grid-template-columns:minmax(0,1fr)}.metric-original-detail .source-frame{height:auto;min-height:8rem}.metric-original-detail .source-frame img{max-height:24rem;height:auto}}
@media print{.plugin-metrics section.metric-original-detail{display:block;break-before:page}.metric-original-detail .source-nav{display:none}}
</style>"""

_SHA = re.compile(r'[a-f0-9]{64}\Z')
_ASSET = re.compile(r'(?:(?:\.\./){1,2})?original_images/(?:[a-zA-Z0-9_-]+/)*([a-f0-9]{64})\.(png|gif|jpg|jpeg|tif|tiff|bmp|webp)\Z', re.I)


def e(v):
    return escape(str(v), quote=True)


def _fmt(v):
    return format(v, ",.7g")


def _same(a, b):
    return all(type(x) in (int, float) and isfinite(x) for x in (a,b)) and isclose(a,b,rel_tol=1e-10,abs_tol=1e-14)


def _asset(im):
    if not isinstance(im,dict):
        return False
    digest, uri, name = im.get("sha256"), im.get("href"), im.get("member")
    if not all(isinstance(s,str) and s for s in (digest,uri,name)):
        return False
    m = _ASSET.fullmatch(uri)
    return bool(m and _SHA.fullmatch(digest) and m.group(1)==digest and all(
        type(im.get(k)) is int and im[k]>0 for k in ("width","height")))


def _verified_side(side):
    if not isinstance(side,dict):
        return False
    imgs=side.get("images")
    return (isinstance(imgs,list) and bool(imgs) and type(side.get("source_count")) is int and
            side["source_count"]>=len(imgs) and all(_asset(im) for im in imgs) and
            len({i["member"] for i in imgs})==len(imgs))


def _archive_link(im):
    return f'<a class="source-file-link" href="{e(im["href"])}"><code>{e(im["member"])}</code></a>'


def _card(side, im, role, row):
    target=role=="target"
    title="This run" if target else "Earlier good run"
    meta=[v for v in (side.get("instrument"), str(side.get("date") or "")[:10], side.get("physical_run_id")) if v]
    name=PurePosixPath(im["member"]).name
    uri=e(im["href"])
    ext=im["href"].rsplit(".",1)[1].lower()
    alt=e(f'{title}: original {row["plugin"]} output {name}')
    image=(f'<a class="source-frame" href="{uri}" aria-label="Open full original: {alt}">'
           f'<img class="source-original-image" src="{uri}" loading="lazy" decoding="async" '
           f'width="{im["width"]}" height="{im["height"]}" alt="{alt}"></a>' if ext not in ("tif","tiff") else
           f'<p>TIFF image · use the original file link below to view at full resolution.</p>')
    return (f'<figure class="source-plate {role}"><span class="source-label">{title}</span>'
            f'<span class="source-identity">{e(" · ".join(map(str,meta)))}</span>'
            f'<span class="source-value">Metric: {_fmt(side["value"])} {e(row["unit"])}</span>'
            +image+f'<figcaption><strong>{e(name)}</strong> · {im["width"]} × {im["height"]} px'
            f'<br><a class="source-full-original" href="{uri}">Open full original</a></figcaption></figure>')


def _files(side, label):
    images=side['images']
    return (f'<details class="source-files"><summary>{e(label)} · {len(images)} original file'
            f'{"s" if len(images)!=1 else ""} (plugin-relative labels)</summary><ul>'
            + "".join("<li>"+_archive_link(im)+"</li>" for im in images)+"</ul></details>")


def _pair_indices(entry, t, p):
    if not p:return []
    pairs=[]; seen_t=set();seen_p=set()
    for mapped in entry.get("pairs") or ():
        if not isinstance(mapped,dict): return []
        i,j=mapped.get("target_index"),mapped.get("peer_index")
        if (type(i) is not int or type(j) is not int or not 0<=i<len(t["images"]) or
                not 0<=j<len(p["images"]) or i in seen_t or j in seen_p):
            return []
        a,b=t["images"][i],p["images"][j]
        if a.get("match_key",a["member"].casefold()) != b.get("match_key",b["member"].casefold()):
            return []
        seen_t.add(i);seen_p.add(j);pairs.append((i,j))
    return pairs


def gallery_markup(native, oid, row, peer_id):
    """Primary row action and linked section; no changes to stored peer records or their tests."""
    feature=row["feature"]
    if native is None: return "", ""
    if ".image." not in feature:
        return '<small class="source-unavailable">No source image: this metric is a structured plugin result.</small>', ""
    data=(native.get("features") or {}).get(feature,{}) if isinstance(native,dict) and native.get("observation_id")==oid else {}
    status=data.get("status")
    t,p=data.get("target"),data.get("peer")
    if (status not in ("available","target_only") or not _verified_side(t) or
            t.get("observation_id")!=oid or not _same(t.get("value"),row.get("target"))):
        reason=data.get("reason") if status=="unavailable" else ""
        return (f'<small class="source-unavailable">Original plugin image unavailable.'
                f'{" "+e(reason) if reason else ""}</small>', "")
    key=peer_id.replace("metric-peer-","metric-original-",1)
    members=dict(zip(row["peer_run_ids"],row["peer_values"]))
    if (status!="available" or not _verified_side(p) or not t.get("physical_run_id") or
            not _same(p.get("value"),members.get(p.get("physical_run_id"))) or
            not _same(p.get("physical_run_value"),members.get(p.get("physical_run_id"))) or
            p["physical_run_id"]==t["physical_run_id"]):
        p=None
    pairs=_pair_indices(data,t,p)
    if not pairs:p=None
    def plate(pair):
        i,j=pair
        return ('<div class="source-pair'+('' if p else ' solo')+'">'+_card(t,t["images"][i],"target",row)+
                (_card(p,p["images"][j],"peer",row) if p else "")+"</div>")
    n=t["source_count"]
    metric_info=(f'The target metric summarizes {n} source images. A single panel does not determine the flag.'
                 if n>1 else 'The target metric comes from one source image.')
    if p:
        pool=row["peer_runs"]
        comparison=(f'The same plugin view is shown for one actual earlier good run from the {pool}-run reference '
                    f'({e(row["reference_mode"])}). Its metric is {_fmt(p["value"])} {e(row["unit"])}; '
                    f'the numerical reference median is {_fmt(row["median"])}. The image is not an average.')
    else:
        comparison='No verified matching peer image is displayed. The numerical reference is still available.'
        if status=="target_only" and data.get("reason"):
            comparison += " "+e(data["reason"])
    first=plate(pairs[0] if pairs else (0,None))
    extra=""
    if len(pairs)>1:
        extra=(f'<details class="source-files"><summary>More matched views ({len(pairs)-1})</summary>'
               +''.join(plate(pair) for pair in pairs[1:])+'</details>')
    act=(f'<a class="metric-original-action" href="#{key}" aria-label="View original plugin images: '
         f'{e(row["plugin"])} {e(row["label"])}">View original plugin images</a>')
    detail=(f'<section class="metric-original-detail" id="{key}" tabindex="-1" aria-labelledby="{key}-heading">'
            '<span class="source-eyebrow">Original plugin images · from CSA</span>'
            f'<h3 id="{key}-heading">{e(row["plugin"])} · {e(row["label"])}</h3>'
            f'<p class="source-intro"><strong>{e(row["flag"]).capitalize()}:</strong> {_fmt(t["value"])} {e(row["unit"])} '
            f'vs. prior good-run 5th–95th range {_fmt(row["q05"])}–{_fmt(row["q95"])}. '
            f'{metric_info}</p>'+first+f'<p>{comparison}</p>'+extra+_files(t,"Target contributors")
            +(_files(p,"Good-run contributors") if p else "")
            + f'<nav class="source-nav" aria-label="Metric comparison navigation"><a href="#{peer_id}">See all prior good-run measurements</a>'
              f'<a href="#{peer_id}-row">Back to this Top 10 row</a></nav></section>')
    return act,detail
