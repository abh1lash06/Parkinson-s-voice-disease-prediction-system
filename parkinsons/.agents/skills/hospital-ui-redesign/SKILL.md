---
name: hospital-ui-redesign
description: Upgrade the hospital website UI to a modern, mobile-first healthcare design system based on the reference GitHub repository in .agents/skills/hospital-ui-redesign/reference-repo/. Use when redesigning pages, navbars, appointment forms, or doctor/protocol cards.
---

# Hospital UI Redesign Skill

Apply the design system from `.agents/skills/hospital-ui-redesign/reference-repo/` (`bedimcode/responsive-medical-website`) onto existing application pages (`templates/*.html` and `static/css/style.css`).

## Reference Files
- Stylesheet tokens & layout: `.agents/skills/hospital-ui-redesign/reference-repo/assets/css/styles.css`
- Markup patterns (header, hero, cards, sections): `.agents/skills/hospital-ui-redesign/reference-repo/index.html`
- Interactive navigation/scroll behavior: `.agents/skills/hospital-ui-redesign/reference-repo/assets/js/main.js`

## Design System Rules to Copy
1. **Color Palette** (from `reference-repo/assets/css/styles.css`):
   - Primary accent: `--first-color: hsl(218, 94%, 45%)`, hover `--first-color-alt: hsl(218, 100%, 40%)`
   - Secondary accent: `--second-color: hsl(200, 85%, 64%)`
   - Headings / Navy: `--title-color: hsl(218, 48%, 22%)`, Dark surface: `--dark-color: hsl(218, 68%, 18%)`
   - Body text: `--text-color: hsl(218, 8%, 36%)`, Muted: `--text-color-light: hsl(218, 8%, 54%)`
   - Surfaces: `--body-color: hsl(0, 0%, 100%)`, `--white-color: hsl(218, 100%, 98%)`, `--gray-color: hsl(0, 0%, 92%)`
2. **Typography**:
   - Use `"Montserrat", sans-serif` (with system sans-serif fallback) and the responsive type scale (`--h1-font-size`, `--h2-font-size`, `--h3-font-size`, `--normal-font-size`, `--small-font-size`) scaling cleanly at `min-width: 1150px`.
3. **Card Styles & Department/Protocol Grids**:
   - Use crisp white/soft-tinted cards (`--white-color` / `--body-color`) with subtle borders, rounded corners, and responsive CSS grids (`1` column on 390px mobile, `2–3` columns on desktop) for clinical protocols, specialist guidance cards, and result summaries.
4. **Mobile-First Layout & Sticky Header**:
   - Maintain a sticky mobile-first header (`z-index: 100`) with a quick **Emergency Call** (`tel:911`) CTA, zero horizontal overflow at `390px` and `1280px`, and touch-friendly (`min-height: 44px`) buttons and form controls.
   - Always preserve non-diagnostic medical disclaimers and existing Flask routes/Jinja blocks when applying styling updates.
