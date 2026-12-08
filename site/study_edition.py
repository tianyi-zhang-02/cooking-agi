def illustration(notes):
    if notes:
        left = "M86 39 Q57 20 20 26 L33 73 Q63 68 98 87 Z"
        right = "M86 39 Q111 14 149 11 L161 55 Q127 60 98 87 Z"
        pages = ""
        for depth in (8, 5, 2, 0):
            pages += f'<g transform="translate(0 {depth})"><path d="{left}"/><path d="{right}"/></g>'
        art = f'<g fill="var(--page)" stroke="var(--edge)" stroke-width="1.05">{pages}</g>'
        art += '<path d="M114 23 Q121 19 128 17 L131 30 L126 29 L122 34 Z" fill="var(--tint-ink)"/>'
        for offset in (0, 6, 12):
            art += f'<path d="M34 {37+offset} Q56 {34+offset} 75 {46+offset}" fill="none" stroke="var(--rule-art)" stroke-width="1.3"/>'
    else:
        art = '<g stroke="var(--edge)" stroke-width="1.15" stroke-linejoin="round"><path d="M26 44 L128 14 L157 64 L55 94 Z" fill="var(--tint-ink)"/><path d="M22 39 L129 13 L151 63 L44 89 Z" fill="var(--page)"/><path d="M31 22 L142 22 L141 78 L30 78 Z" fill="var(--page)" transform="rotate(-7 85 50)"/></g>'
        art += '<g transform="rotate(-7 85 50)" fill="none"><path d="M43 41 h8 m-8 8 h8 m-8 8 h8" stroke="var(--rule-art)" stroke-width="2"/><path d="M60 41 h47 m-47 8 h33 m-33 8 h40" stroke="var(--edge)" stroke-width="1.3"/><path d="M117 28 v16 l5-4 5 4 V28" fill="var(--tint-ink)"/></g>'
    return f'<svg class="edition-art" viewBox="0 0 178 105" focusable="false" aria-hidden="true">{art}</svg>'
