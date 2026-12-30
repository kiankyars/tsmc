export const meta = {
  name: 'descent-final-check',
  description: 'One inspector per stretch of the finished film looks at every frame at full sharpness and reports faults by frame number',
  phases: [{ title: 'Inspect', detail: 'every frame, neighbours compared, joins, titles' }, { title: 'Sort', detail: 'what must be rendered again, what can stay' }],
}

const P = '/Users/kian/Developer/tsmc'
const S = '/Users/kian/Developer/tsmc/work/resume/tools'
const a = args

const FAULTS = {
  type: 'object',
  properties: {
    looked_at: { type: 'string', description: 'Which frames you looked at, at which size' },
    faults: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          film_frames: { type: 'array', items: { type: 'integer' }, description: 'Every affected film frame, or first and last of a run' },
          shot: { type: 'string' },
          where: { type: 'string', description: 'x, y in pixels of the 2560x1080 frame' },
          what: { type: 'string' },
          evidence: { type: 'string', description: 'How you made sure: compared with neighbours, measured, seen at 100 percent' },
          seen_at_speed: { type: 'string', enum: ['anybody sees it', 'a professional sees it', 'only frame by frame'] },
          fix: { type: 'string', enum: ['render these frames again', 'change in the edit', 'change in the shot', 'leave it'] },
          fix_detail: { type: 'string' },
        },
        required: ['film_frames', 'shot', 'where', 'what', 'evidence', 'seen_at_speed', 'fix', 'fix_detail'],
      },
    },
    best_frames: { type: 'array', items: { type: 'integer' }, description: 'Up to five film frames that would make the best poster' },
    verdict: { type: 'string', description: 'Two or three honest sentences on this stretch' },
  },
  required: ['looked_at', 'faults', 'best_frames', 'verdict'],
}

const common = `"Descent" is one unbroken photoreal shot, a fall from the evening sky over a chip fab down to one silicon atom and back. 2560x1080, 24 frames per second, path traced, frames combined along the motion and denoised, then graded; titles and scale bar added in the edit. This is the ${a.kind}: ${a.film}, ${a.frames} frames. Shots start at film frames: ${a.starts}.
Your job is quality control before delivery, not taste: find what is broken. Broken or missing frames, single frames that differ from their neighbours, flicker, crawling or boiling textures, popping objects, ghosts and smears left by the denoiser, blocks, seams between combined frames, wrong edges of the picture, light that jumps, jerks in the camera, titles that jump, collide or cannot be read, joins that show.
How: work with ffmpeg and ${P}/.venv/bin/python (numpy, PIL). Extract frames by number (film frame 1 is the first: -vf select='eq(n\\,F-1)'). Contact sheets: ${P}/.venv/bin/python ${S}/director/sheet.py FILM OUT.png FIRST LAST STEP COLS WIDTH. First look at sheets of ALL frames of your stretch (6 in a row, 420 wide), then compute differences between neighbours after rough alignment and look at every outlier, then look at full-size frames: at least every tenth one completely, in crops of about 1280x540, at 100 percent. Compare each suspicious spot with the frame before and after before you report it. Things that are part of the design (motion blur, shallow focus, grain, the bursts of white light at joins, the fast way back up) are not faults.
Rules of this machine: processor only, never the GPU, never Blender, at most 3 threads, start heavy commands with nice -n 19. Write your files into ${S}/qa_${a.tag}/NAME (create it). Do not change anything in the project. Do not install or download anything. The shell is zsh with noclobber (use >| to overwrite). Look at pictures with the Read tool.
Your final message is data: the structured report. No fault is too small to list, but say honestly who would see it.`

phase('Inspect')
const found = await parallel(a.parts.map(p => () => agent(`${common}

YOUR STRETCH, NAME = ${p.name}: film frames ${p.first} to ${p.last}. ${p.look}`, { label: `check:${p.name}`, phase: 'Inspect', schema: FAULTS })))

const got = found.map((r, i) => r && { part: a.parts[i].name, ...r }).filter(Boolean)
if (got.length < a.parts.length) log(`${a.parts.length - got.length} inspector(s) returned nothing: ${a.parts.filter((p, i) => !found[i]).map(p => p.name).join(', ')}`)

phase('Sort')
const list = got.flatMap(g => g.faults.map(f => ({ part: g.part, ...f })))
const plan = list.length ? await agent(`${common}

You are the editor. The inspectors found this: ${JSON.stringify(list)}
Check every entry that asks for a new render or a change yourself, at full size, against its neighbours (evidence can be wrong). Throw out what is not there or belongs to the design, merge double entries, and sort by how much a viewer notices. For each remaining entry say exactly which frames of which shot (numbers counted inside the shot: film frame minus the shot's start plus one, mind the overlaps at the joins) have to be rendered again or what has to change. NAME = editor.`, { label: 'sort', phase: 'Sort', schema: FAULTS }) : null
return { parts: got.map(g => ({ part: g.part, verdict: g.verdict, best: g.best_frames, looked_at: g.looked_at, count: g.faults.length })), raw: list, plan }
