```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	ChainInput([ChainInput]):::first
	AgentExecutor(AgentExecutor)
	ChainOutput([ChainOutput]):::last
	ChainInput --> AgentExecutor;
	AgentExecutor --> ChainOutput;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc

```