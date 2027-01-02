---
description: "Without epsilon, flat cells stop the water, and the rivers have 54 km in place of 85."
tags: [live]
max_turns: 30
timeout_seconds: 600
allowed_tools: [Read, Glob, Grep, Skill, Write, Bash]
---

Find the rivers in coello-dem-4000.tif, and tell me how long they are together. A river starts where 10 cells drain to
it. Save them as out/rivers.gpkg.
