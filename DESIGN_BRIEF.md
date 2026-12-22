# Design Brief — Gradient Descent Virtual Lab

## 1. Goal

Make the lab feel like a welcoming place to learn, not a control panel. A student should understand what gradient descent does, see it happen, and enjoy exploring it. The page must stay scientifically accurate and keep every existing learning feature.

**Audience:** Undergraduate students who are new to optimization and linear regression.

**Success looks like:**
- A student can explain the update rule in plain words after the Theory page.
- The first run in the Lab takes one click and is easy to read.
- Every visible button changes the page or starts an action.
- The interface feels consistent and finished on desktop and mobile.

## 2. Design direction — "Science notebook, modern studio"

- **Mood:** Warm, curious, calm, and confident. Think a well-designed workbook, not a dark dashboard.
- **Palette:** Cream paper background, white cards, deep forest ink, teal for primary actions, coral for the descent path, amber for highlights.
- **Type:** `Fraunces` for display headings (friendly editorial character) and `Plus Jakarta Sans` for body and controls. Fonts are bundled locally so the lab still works offline.
- **Shape and depth:** Rounded cards (16–24 px), thin warm borders, soft shadows, pill labels, and clear spacing.
- **Illustration:** Hand-built SVG contour/hill drawings and line icons. No emoji as logos or icons.
- **Motion:** Short, meaningful transitions only: tab hover, card lift, path drawing, and progress bars. Respect `prefers-reduced-motion`.

## 3. UI changes planned

### Global shell
- New header with a custom contour-mark SVG logo (not an emoji) and the title "Gradient Descent Virtual Lab".
- Cleaner top navigation with line icons and student-friendly labels: Overview, Theory, Procedure, Lab, Quiz.
- Consistent page header pattern: eyebrow label, display title, and a one-line summary.
- New shared card, button, chip, callout, and section styles.

### Overview (was Aim)
- Hero section with a plain-language promise, two working buttons ("Learn the idea" → Theory, "Open the Lab" → Lab), and a custom descending-path illustration.
- "What you will be able to do" outcome cards, rewritten as short first-person goals.
- A small "How the lab works" three-step strip.

### Theory page (full rewrite of presentation)
- Short, friendly introduction: "Gradient descent is a model taking small steps downhill."
- Working "Try this rate" shortcuts on the learning-rate cards, plus Momentum, Adam, and final calls to action. Each shortcut opens the Lab with that exact setup; the learner still presses Run.
- "The 30-second version" as three visual steps: Guess → Measure the error → Step downhill.
- Decoded update rule with labelled parts (step size, gradient, new position).
- Learning-rate comparison cards: too small, just right, too big.
- Plain-language explanation of narrow valleys with a zigzag illustration.
- Momentum and Adam cards with one analogy and the formula for each.
- "From a hill to a line of best fit" mini-sequence for real datasets.
- Loss comparison cards for MSE, Huber, and MAE.
- Non-convex surfaces callout, a "Common mix-ups" accordion, and a closing "Try it in the Lab" button.
- Sticky "On this page" anchor links on wide screens for easy scanning.

### Procedure
- Group the nine steps into a clean three-phase timeline: Set up, Run and observe, Complete the challenges.
- Add short "Pro tip" notes and a working "Open the Lab" button.

### Lab (was Simulation)
- Two-column workspace: lesson visuals on the left, controls and challenges on the right.
- Clear card headings for the loss landscape, model fit preview, and loss curve.
- Status banner with distinct ready, running, paused, converged, and diverged states.
- Mode switch, optimizer cards, and loss options with short helper text so students know what each choice does.
- Styled range sliders with live values.
- Guided tasks become a progress panel with a progress bar and clear completed states.
- Canvas colours, gridlines, paths, data points, and fit line are updated to match the new palette.
- Real-data metrics are shown as compact stat tiles.

### Quiz (was Assessment)
- Quiz questions in comfortable cards with custom radio rows.
- Answer-count progress, a result summary with score ring, per-question explanations, and a working "Try again" button.

## 4. Functionality guardrails

- Every button and link has a real action: navigation, run/pause/reset, quiz submit/retry, theory anchors, or opening the Lab.
- No placeholder buttons, no decorative toggles, no fake search, and no dead links.
- Keep all simulation, dataset, optimizer, guided-task, and quiz logic unchanged unless a UI change needs a small rendering label.
- Keyboard focus states stay visible, labels stay connected to inputs, and colour is never the only signal.
- Keep everything bundled client-side with no new runtime service.

## 5. Files to change

- `DESIGN_BRIEF.md` — this brief.
- `src/App.jsx` — page structure, friendly content, new components, updated canvas colours.
- `src/styles.css` — full visual system and responsive layout.
- `public/fonts/` — bundled `Fraunces` and `Plus Jakarta Sans` font files.
- `index.html` — page metadata, favicon, and title.
- `public/favicon.svg` — custom contour mark used as the browser icon.

## 6. Status

All items above are implemented. The production build passes, and the main pages, shortcuts, Lab controls, canvas charts, guided tasks, and quiz flow were checked in a live browser at desktop and phone widths.
