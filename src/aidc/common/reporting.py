"""Shared HTML table formatting used by the original scheduling reports."""

import html


def table(rows):
    keys = list(rows[0])
    def fmt(x):
        if x is None:
            return '—'
        return f'{x:.4f}' if isinstance(x, float) else html.escape(str(x))
    return '<div class="scroll"><table><tr>'+''.join(f'<th>{html.escape(k)}</th>' for k in keys)+'</tr>'+''.join('<tr>'+''.join(f'<td>{fmt(r[k])}</td>' for k in keys)+'</tr>' for r in rows)+'</table></div>'
