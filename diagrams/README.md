# Diagrams

Mermaid source diagrams visualizing architecture concepts. Render using VS Code Mermaid preview, GitHub Markdown, or Mermaid CLI.

## Files

| Diagram | File | Description |
|---------|------|-------------|
| Component Map | `architecture-component-map.mmd` | High-level logical components and Azure resource interplay |
| Data Flow | `data-flow.mmd` | End-to-end transformation from raw audio to synthesized speech |
| Prompt Cycle | `prompt-cycle-sequence.mmd` | Sequence of interactions in a single generation/validation cycle |
| Treatment Loop | `treatment-evaluation-loop.mmd` | Experimental variant exploration and evaluation feedback loop |
| Infra Modules | `infra-modules.mmd` | IaC modules and resource relationships (Bicep/Terraform) |

## Rendering (CLI Example)

```pwsh
# Install mermaid CLI if needed (requires Node):
npm install -g @mermaid-js/mermaid-cli

# Render to PNG or SVG
mmdc -i diagrams/architecture-component-map.mmd -o diagrams/architecture-component-map.svg
mmdc -i diagrams/data-flow.mmd -o diagrams/data-flow.svg
```

## Update Guidelines

1. Prefer concise node labels; expand definitions in `ARCHITECTURE.md`.
2. Keep directional flow consistent (top-to-bottom or left-to-right) per diagram.
3. Reflect new modules or pipelines in both the diagram and architecture doc together.
4. Version significant changes via commit messages referencing impacted sections.

## Future Enhancements

- Add provenance overlay diagram (hashing + lineage tracking).
- Integrate retrieval augmentation nodes once implemented.
- Provide interactive web rendering (e.g. D3 or Mermaid live) in interface app.

---
Maintained for clarity and onboarding velocity.
