# DESCENT (chip fab film): state and how to go on

Finished on 24 December 2026. All frames are rendered; nothing is queued or running.

**The film:** one unbroken shot, 1674 frames = 69.75 s, 2560x1080, 24 fps, Cycles, synthesised sound, loops. Sky at dusk > roof hatch > fan deck > cleanroom > EUV source > optics > wafer > copper wiring > transistor > silicon crystal > one atom > white > back up to the sky.

- `film/descent.mp4`: the master, HEVC 10 bit. `film/descent_h264.mp4`: the same for any player. For an endless loop use the sound `work/sound.wav` (AAC adds 11 ms).
- Finished frames before titles and grading: `work/stable/SHOT/*.exr` (transistor 94-280: `work/assets/transistor/light/`).
- **Film frame = scene start + scene frame - 1.** Starts: exterior 1, plenum 239, cleanroom 326, source 593, optics 829, wafer 982, wiring 1106, transistor 1271, way back up 1551-1674 (`post/rewind.py`).

## Changing something

1. Render frames again: move them out of `work/stable/SHOT`, then run `/Users/kian/Developer/tsmc/.venv/bin/python -m fab.farm --shots SHOT --spp SHOT=N --threads 5` with the absolute path (Futures' guard stops large jobs started as `.venv/bin/python`). It renders exactly the missing frames. The GPU broker must run: `python -m fab.share --mine SECONDS --keep`. Samples used: 14, repairs 24 to 144. New frames next to old ones show a step: blend over 4 to 6 frames. **Not more than 48 samples in the exterior:** at 144 the denoiser turned lamplight on the roof into white worms. Exterior 199-220 is therefore a mix (`work/resume/tools/hatchmix.py`): the sharp picture only softly around the hatch. Always look at the whole picture, not only at the repaired spot.
2. Exterior -7 to 204 also went through `post/steady.py`, which calms lamp-lit spots. It needs the **unsteadied** frames (`work/resume/before_23dec/stable/exterior`, newer ones in `before_24dec/unsteady/exterior`) and motion vectors (`work/resume/tools/aux_loop.sh`).
3. Film: `work/resume/tools/mkfilm.sh /Users/kian/Developer/tsmc film/NAME.mp4` (13 min; also checks for missing frames and flashes, which must stay at or under 3.0). H.264: `python -m post.assemble --final --h264 slow --audio work/sound.wav --out film/NAME.mp4`.
4. Inspection of the finished film by fresh agents: `work/resume/tools/final_check.js`.

## Good to know

- Memory is the bottleneck: one cleaning at a time, at most one preview beside a render. The farm stops itself under 6 GB of free disk.
- Do not edit `shots/transistor_light.py` or `transistor_view.py`: every change throws the crystal frames away.
- Wafer 108-132 uses the wiring's materials and first frames. Do not rename `shaft`, `shaft_bolts`, `roof` in the fan deck. Source and cleanroom share a frozen copy of the vessel (`cleanroom_vessel_*.py`).
- Repaired by calculation, not by rendering: optics 38 and 39 (light jump on plate and bar), single white dots in exterior 234-238 and plenum 51, a few specks in cleanroom and optics. A new render of these frames brings the faults back.
- Earlier versions of everything changed at the end: `work/resume/before_23dec`, `work/resume/before_24dec`. Notes per scene: `work/notes/`. Free to delete if space is needed: `work/preview` (13.5 GB of test pictures).

## Known weak spots

- Nobody has listened to the sound; it was only measured (-16.0 LUFS).
- Exterior: slight twinkling on the pipe rack 191-198; floodlight turning white 224-226.
- Fan deck: smeared turn 11-15; the technician does not move.
- Cleanroom: ragged edges on fast near things; sparkle in the purple window 178-195.
- Source: quick lilac drop 228-231; nearly black for a few frames between flashes; small hitch 140-148.
- Optics: small holes smeared on the dark discs 80-102.
- Wafer: bright bar at the right edge 52-76.
- Wiring: soft gap 30-37; light bands going out 158-161.
- Transistor: smooth rows turn into atoms along a visible front 30-51.
- Way back up: rests of the inner picture for one or two frames at 1591-1592 and 1618-1619; the flight brakes quickly at 1635-1638.
