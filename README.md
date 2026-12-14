# Light Placer Editor 3D

Laminin's Light Placer Editor (`LightEditor original.py`, as he sent it 2026-12-12) with a
3D viewer built in. The editor itself is unchanged apart from the additions listed below.

## Run it

- The program: `dist\Light Placer Editor 3D.exe` (one file; built by `build exe.py`).
- From source: `pip install -r requirements.txt`, then `python LightEditor.py`.
- Linux: `pip install -r requirements.txt`, then `python "build linux.py"` (it takes the DejaVu
  fonts from the system) gives `dist/Light Placer Editor 3D`; Tkinter is the system package
  (python3-tk / tk / python3-tkinter).
- The viewer on its own (picture tests): `venv\Scripts\python.exe viewer.py --json <file> --entry N [--shot out.png]`.

## What was added to the editor (LightEditor.py)

- a **3D VIEWER** section: where the game data comes from (Auto = the MO2 instance or Data
  folder the loaded files live in; or a ModOrganizer.ini + profile; or a Data folder) and
  **Open 3D Viewer**, which shows the selected search result, else the first result, else
  the first entry of the loaded files (and the first entry of every newly loaded file);
  in the viewer Up / Down steps through the file's entries;
- the viewer's progress and results in the editor's title bar and log (its errors too);
- **Browse Files…** beside Search: the Lights window lists every loaded file by folder (with
  its light count); a click on a file, a folder or All files shows every light in it, ready to
  edit, with nothing typed. A typed search works as before and shows in the same window.
  A double-click on a file (or Enter) shows its first light in 3D; a right click on a file,
  folder or row opens a menu (View in 3D, show its lights, open the file, show it in its folder,
  copy its path, expand / collapse, select all);
- the viewer starts hidden as soon as Light Placer files are loaded, so Open 3D Viewer shows
  the scene at once; closing the viewer only hides it while the editor runs;
- **View in 3D** (and F3) in the search results: shows the selected row's entry;
- every edit is passed to the viewer as it is made (before Save), and a light clicked in
  3D selects its row in the results;
- **Undo / Redo** (buttons beside Save All Files, Ctrl+Z / Ctrl+Y, also from the viewer): every apply, bulk
  rule, ID edit, added / removed light or entry and dragged light is one step (the last 200 kept);
- the edit panel's second row: points, offset, rotation, color (with a color picker), flags, whiteList and
  blackList of the selected light(s);
- the row menu adds Duplicate / Delete this light and Duplicate / Delete this entry;
- `--lightview` starts the same program as the viewer (one exe carries both).

## The viewer (lightview\)

With the surroundings on, the room's own lights shine too (**J** switches them off and on): every light
reference placed around the object (its record's color and flags, its own radius offset and XLIG fade
offset; one that starts off stays off) and the loaded files' Light Placer lights on the other objects
there, each kept to its whiteList / blackList. They are counted in the top panel and listed when one is
selected (Tab); the editor's light list stays the entry's own.

The three panels (the object, the selected light, the keys and view) are see-through, and a click on a
panel's top line ([-] / [+]) folds it to that line or opens it again; the keys panel keeps its status
line when folded.

New keys: Ctrl + left drag a light moves it (the editor writes its point or offset, undoable); F12 saves a
picture into Pictures\Light Placer Editor; O shows the saved file in place of the edits; K plays the LIGH
record's flicker / pulse; Y steps a sun and sky (morning, noon, evening, night) with its own shadow map.

The viewer opens with the surroundings on (**C** switches them off and on): the object where
the game places it, with every object placed within 2048 units of it in its cell (an interior)
or worldspace, drawn and lit by the entry's lights; **,** and **.** step through its placements.
A placement the light's whiteList names (the reference, its cell or its worldspace) is shown
first, and the screen says whether the place shown gets the light in game. Objects a quest
turns on later and editor markers are left out, unless the object itself is one of them: then
it is shown with the set it is turned on with. Outdoors the ground is drawn from the game's land
heights, painted with its own land textures and vertex colors. The placed objects of the whole
load order are kept on disk as one file per load order, so only the first time is slow.

Inside, the room is lit the way the game lights that cell (**I** switches it off and on): the
cell's own lighting, every part it takes from its lighting template, and its imagespace - the
directional ambient colors, the directional light, the fog (near and far colors and distances,
power, max) and the imagespace's saturation, brightness, contrast and tint. Inside a room
marker's box the room's own template and imagespace count. Luma Utility's files are read the way Luma
reads them (its source, github.com/Minizbot2012/LumaUtil, `include/Config`): only plugins whose
description holds "[Luma]" own files, in load order, each file's fields over the earlier ones, a file
that does not parse skipped whole - `Luma\Cell\...` (a room's lighting, template, imagespace, flags),
`Luma\ObjectReference\...` (a room marker's template and imagespace), `Luma\LightingTemplates\...`,
`Luma\ImageSpaces\...` and `Luma\Light\...` (a light record's color, radius, flags and fade - so a Light
Placer light shows the values the game uses). The screen names the Luma files, the room, the template
and the imagespace; a cell that uses sky lighting is named (the weather lights it in game). Outdoors the game lights a place by its weather, which the viewer does
not read (Y steps a sun and sky instead).

A reference a plugin removed the xEdit way (initially disabled and moved to z -30000) is never drawn
as surroundings; when it is the placement shown, it stands where the plugin before the removal put
it, and the screen names the plugin that removed it (the game shows nothing there).

Mouse: left drag orbits, a click on a light selects it (Esc clears it), a click on a placed object
shows that object at that placement and opens its Light Placer entry in the editor's Lights window
(one object after another in a room; every object around it with a Light Placer entry in the loaded files carries a white dot - a click on a dot switches to it at once, the room and the camera staying exactly where they are; U hides every panel and marker for a clean picture of the scene), a double-click zooms in on the
spot under the cursor; middle drag pans and a middle click centres the view on the spot; right
drag pans and a right click opens a menu of the view's switches (each with its key); Alt or
Ctrl + right drag zooms, the wheel zooms; the back / forward mouse buttons step the file's
entries. Closing the viewer beside the editor only hides it; it starts hidden as soon as files
are loaded, so Open 3D Viewer shows the scene at once.

| file | what it does |
|---|---|
| `nif.py` | SSE / LE NIF reader (BSTriShape family, NiTriShape / NiTriStrips, SSE skinning through NiSkinPartition, shader / alpha properties, switch nodes); unknown blocks skipped by size |
| `bsa.py` | BSA 104 / 105 reader (zlib / LZ4) |
| `refs.py` | every placed object of the load order (REFR: base, position, rotation, scale, cell, worldspace), merged like the engine, for the surroundings (C); each interior's lighting, template and imagespace |
| `vfs.py` | the data as the game sees it: MO2 priority (overwrite, modlist.txt, game Data), loose over archives, INI + plugin archives in load order; directory listings and archive directories cached (archive directories on disk too) |
| `esp.py` | plugin reader: LIGH records (DATA = CommonLibSSE OBJ_LIGH, FNAM fade) and every form's model (ARMO through its armatures, RFCT through its art object), lighting templates (LGTM) and imagespaces (IMGS); merged by load order; cached on disk per plugin |
| `luma.py` | Luma Utility's files: which plugins own them, where they stand, how each kind changes its form |
| `celllight.py` | an interior's lighting: the cell's XCLL, the parts its inherit flags take from its lighting template (LGTM), and its imagespace (IMGS), or a Luma Utility room file over them |
| `placer.py` | Light Placer 5.2's placement rules (LightData.cpp GetOrCreateNode, Manager.cpp, RE.cpp GetPointAttachNode / IsUnderInactiveSwitchNode, ConfigData.h filters) and Community Shaders' inverse-square brightness / reach (RadiusMath.h) |
| `scene.py` | the loaded files as Light Placer's model / form tables, PBR NIF Patcher texture swaps, one view at a time |
| `gfx.py` | moderngl (OpenGL 3.3) renderer: per-pixel lights with their real falloff, normal / glow maps, alpha test / blend, effect shaders, omni shadow maps for Shadow lights (redrawn only when they change), markers, reach rings, reach map |
| `hud.py`, `app.py` | the window, camera, input, text overlay, the pipe to the editor |
| `link.py` | the editor's side of the pipe |

Caches: `%LOCALAPPDATA%\LightPlacerViewer\` on Windows, `~/.cache/LightPlacerViewer/` on Linux
(plugin index, archive index, placed objects, `viewer log.txt`).

Not simulated (named on screen where they apply): conditions, keyframe controllers, external
emittance, whiteList / blackList forms other than a reference, cell or worldspace (a whiteList
whose plugins are all missing is shown as dropped), particles, billboard turning, True PBR shading (PBR textures are shown),
hemi / spot shadow shapes (drawn as omni).
