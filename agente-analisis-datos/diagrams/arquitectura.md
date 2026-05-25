# Arquitectura del Agente de Análisis de Datos

A continuación se presenta el diagrama de orquestación de componentes usando sintaxis Mermaid. Puedes visualizarlo usando extensiones de VS Code o en [Mermaid Live Editor](https://mermaid.live).

```mermaid
flowchart TD
    %% Definición de estilos
    classDef usuario fill:#E1F5FE,stroke:#0288D1,stroke-width:2px,color:#000
    classDef agente fill:#E8F5E9,stroke:#388E3C,stroke-width:2px,color:#000
    classDef memoria fill:#FFF3E0,stroke:#F57C00,stroke-width:2px,color:#000
    classDef tool fill:#F3E5F5,stroke:#7B1FA2,stroke-width:2px,color:#000
    classDef data fill:#ECEFF1,stroke:#455A64,stroke-width:2px,color:#000
    classDef rag fill:#E0F7FA,stroke:#0097A7,stroke-width:2px,color:#000

    %% Componentes Principales
    User[👤 Usuario / Sistema]:::usuario
    Agent[🤖 LangChain ReAct Agent\n(GPT-4o)]:::agente
    
    %% Módulo de Memoria (IE3)
    subgraph Módulo de Memoria
        ShortTerm[(🧠 Buffer\nCorto Plazo)]:::memoria
        LongTerm[(💾 JSON Log\nLargo Plazo)]:::memoria
    end

    %% Módulo RAG (IE4)
    subgraph Recuperación Semántica
        Docs[📄 Reportes Históricos]:::data
        Embed[OpenAI Embeddings]:::rag
        FAISS[(FAISS Vector Store)]:::rag
    end

    %% Herramientas (IE1)
    subgraph Herramientas del Agente
        Tool1(🛠 leer_datos_csv):::tool
        Tool2(🛠 analizar_tendencias):::tool
        Tool3(🛠 comparar_con_historico):::tool
        Tool4(🛠 generar_reporte):::tool
        Tool5(🛠 exportar_pdf):::tool
    end

    %% Datos y Archivos
    CSV[(📁 CSV Métricas)]:::data
    Output[(📂 Outputs: PDF, PNG, TXT)]:::data

    %% Relaciones y Flujos
    User <-->|Consulta interactiva| Agent
    
    %% Memoria
    Agent <-->|Carga/Guarda Contexto| ShortTerm
    ShortTerm -.->|Persiste por sesión| LongTerm
    
    %% Flujo RAG
    Docs --> Embed
    Embed --> FAISS
    Tool3 <-->|Búsqueda de similitud| FAISS
    
    %% Herramientas
    Agent -->|Invoca según Prompt| Tool1
    Agent -->|Invoca según Prompt| Tool2
    Agent -->|Invoca según Prompt| Tool3
    Agent -->|Invoca según Prompt| Tool4
    Agent -->|Invoca según Prompt| Tool5
    
    %% Lectura y Escritura de Datos
    Tool1 -->|Lee| CSV
    Tool2 -->|Lee datos y guarda Gráfico| CSV
    Tool2 -.->|Guarda PNG| Output
    Tool4 -.->|Guarda TXT| Output
    Tool5 -.->|Genera y Guarda| Output
```

### Justificación de Componentes (IE8)

1. **Agente (LangChain ReAct):** Se utilizó LangChain porque facilita la orquestación modular de herramientas y el patrón ReAct. Este patrón asegura que el modelo "piense" antes de actuar, evitando errores impulsivos y siguiendo el plan estructurado del prompt (IE5).
2. **Modelo LLM (GPT-4o vía GitHub Models):** Es ideal por su alta capacidad de razonamiento lógico, fundamental para discernir si las variaciones en las métricas representan una anomalía que debe ser alertada o una fluctuación normal.
3. **Módulo de Memoria (Corto y Largo Plazo):** 
   - *Buffer en RAM* permite el paso ágil del contexto durante la sesión sin sobrecargar tokens (escalabilidad). 
   - *Persistencia en JSON* cumple con la necesidad de memoria episódica en flujos muy prolongados donde el agente podría ser reiniciado.
4. **Módulo RAG (FAISS + Embeddings):** Permite comparar situaciones actuales con experiencias pasadas documentadas (reportes históricos). FAISS fue elegido por su eficiencia en CPU y su escalabilidad local sin requerir bases de datos vectoriales en la nube.
