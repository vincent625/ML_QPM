"""Compose the versioned flow summary and optional trace as one report panel."""

PANEL = '<section id="csa-flow-rate"'
TRACE = '<section class="panel" id="flow-trace"'
END = '</section>'
SUBHEAD = (
    '<section id="flow-trace" aria-labelledby="flow-trace-heading" '
    'style="border-top:1px solid #dbe6de;margin:.8rem 0;padding-top:.7rem;min-width:0">'
    '<h3 id="flow-trace-heading" style="margin:0;font-size:1rem;line-height:1.3;color:#173c3e">'
    'Sequencing flow trace</h3>'
)


def combine(summary, fragment):
    """Preserve the measured values, trace and both existing deep links."""
    if not fragment:
        return summary
    if not summary.startswith(PANEL) or not summary.endswith(END) or summary.count(END) != 1:
        raise ValueError("Unexpected sequencing flow summary")
    if fragment.startswith(TRACE):
        head, sep, body = fragment.partition('</h2>')
        if not sep or not head.endswith('>Sequencing flow trace') or not body.endswith(END):
            raise ValueError("Unexpected trace header")
        fragment = SUBHEAD + body
    elif not fragment.startswith('<aside id="flow-trace"') or not fragment.endswith('</aside>'):
        raise ValueError("Unexpected sequencing flow fragment")
    # Keep the threshold/source note below the visual, within the same border.
    content, tag, note = summary.rpartition('<p ')
    if not tag or 'Exploratory thresholds' not in note:
        raise ValueError("Missing flow-rate provenance")
    return content + fragment + tag + note


def regroup(page, has_trace):
    """Upgrade sealed reports without reserializing the rest of the document."""
    if page.count(PANEL) != 1 or page.count('id="flow-trace"') != int(has_trace):
        raise ValueError("Flow panel does not match report receipt")
    if not has_trace:
        return page
    start = page.index(PANEL)
    split = page.index(END, start) + len(END)
    if not page.startswith(TRACE, split):
        raise ValueError("Trace is not adjacent to its summary")
    end = page.index(END, split) + len(END)
    return page[:start] + combine(page[start:split], page[split:end]) + page[end:]
