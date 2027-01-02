# Claude Code plugin

The digital-rivers plugin for [Claude Code](https://code.claude.com/docs) lets you describe what you want to know about
an elevation model. Claude calculates slopes, or finds rivers and basins, with digital-rivers. It then checks the
result, and tells you where the files are.

!!! note "Needs a release after 0.7.0"
    The plugin is not part of digital-rivers 0.7.0 or older, so the commands below only work with a later release.

## What you need

- Claude Code
- Python 3.11 to 3.14. If digital-rivers is missing or older than the plugin, Claude offers to install or upgrade it in
  your project's environment
- An elevation model as a file, such as a GeoTIFF. The plugin does not download one. The
  [plugin of earthlens](https://github.com/serapeum-org/earthlens/blob/main/docs/claude-code-plugin.md) does

## Install

Run these two commands in Claude Code:

```
/plugin marketplace add serapeum-org/marketplace
/plugin install digital-rivers@serapeum
```

Then run `/reload-plugins`, or start a new session.

## Your first request

Put an elevation model in the folder, and ask:

> How steep is the steepest place in dem.tif, in degrees?

Claude saves the slope as a file, and tells you the highest value, the unit and the size of the cells. These also work:

> Find the rivers in dem.tif. A river starts where 5 km² drain to it.

> Which area of dem.tif drains to gauge.geojson?

> Which way do the slopes in dem.tif face?

Claude picks the skill for your request. You can also start one yourself:

| Skill | What it does |
|---|---|
| `/digital-rivers:describe-terrain` | Slope, aspect, hill shade and roughness |
| `/digital-rivers:find-rivers` | Fills the model, and finds the flow and the rivers |
| `/digital-rivers:find-basin` | The area that drains to a point, such as a gauge |
| `/digital-rivers:install-digital-rivers` | Finds, installs or upgrades digital-rivers |

## When Claude asks first

- **You did not say where a river starts.** The number of cells that make a river changes how many rivers you get.
- **The model does not say which cells have no data,** and its lowest height looks like a stand-in, such as 0 or -9999.
- **digital-rivers is missing or too old.** Claude names the command, and waits.
- **A file would be replaced** that Claude did not make.

## Check the result

A wrong result can look right. Before you use it, look at these points in the report:

- **The unit of the cells.** If they are in degrees, Claude has to reproject the model to metres first. The report says
  so.
- **The size of the cells.** On large cells, slopes are much smaller than in the field.
- **The area of a basin.** Compare it with the published one of the gauge. If they differ a lot, the point is probably
  on the wrong river.
- **The edge of the model.** If a basin touches it, a part can be missing.

## Update

Run these two commands in a terminal, then `/reload-plugins` in Claude Code:

```bash
claude plugin marketplace update serapeum
claude plugin update digital-rivers@serapeum
```

Updates do not come by themselves, unless you turn them on: run `/plugin`, go to the **Marketplaces** tab, select
`serapeum` and turn auto-update on.

Keep digital-rivers up to date as well. The plugin has the same version number as the release it was written for.

## Problems

For a wrong answer from the plugin, [open an issue](https://github.com/serapeum-org/digital-rivers/issues) with your
request and Claude's reply. Developers find the layout, the tests and the release in the
[README of the plugin](https://github.com/serapeum-org/digital-rivers/blob/main/claude-plugin/README.md).
