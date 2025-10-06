"""Prompt templates (migrated from legacy `prompts.py`).

No behavioral change: constants & helper kept identical so downstream code that
imports these names continues to work. Future refactors may reorganize prompt
responsibilities into dedicated pipeline modules.
"""

import sys
from pathlib import Path
from jinja2 import Template

base = Path(__file__).parent / "data" / "translation"
ROOT = Path(__file__).resolve().parents[4]
SRC = ROOT / 'src/backend'
base = ROOT / 'notebooks/data/translation'

sys.path.append(str(SRC))


def render_prompt(template_str, **kwargs):
    # Intentionally simple helper retained from legacy code.
    template = Template(template_str)
    return template.render(**kwargs)


BASE_PROMPT_TEMPLATE = """
──────────────────────────────────────────────────────────────────────────────
Contexto base (índice vetorial Azure AI Search)
──────────────────────────────────────────────────────────────────────────────
Pasta de origem (PDFs já processados): {{ base }}

• Em vez de ler diretamente arquivos PDF, utilize SOMENTE as referências recuperadas do **índice vetorial do Azure AI Search** (campos disponíveis: file_name, page_number, topic, language_concept, snippet).
• Nunca tente "abrir" ou listar PDFs; assuma que todo o conteúdo permitido chega por meio de uma coleção JSON chamada `referencias_indexadas`.
• Ao transliterar para **a língua indígena especificada: {{ idioma }}**, cite sempre file_name e page_number das referências usadas ou marque `sem_fonte: true` quando não houver suporte explícito.

Macro-tarefas gerais
───────────────────────
1. Gerar falas em português para cada “história” ou “etapa”.
2. Transliterar / traduzir falas usando SOMENTE evidências do índice.
3. Validar fluidez, sentido, gramática e aderência fonética citando fontes do índice.

Regras de Output
───────────────────────
• Saída sempre em JSON puro (nenhum texto fora do JSON).
• Marque termos inventados/sem suporte com “★” e explique no campo *fontes* ou marque `sem_fonte: true`.
• Não repita estas instruções no output.
──────────────────────────────────────────────────────────────────────────────
"""

DIALOGUE_AGENT_PROMPT_TEMPLATE = """
Você é um gerador de diálogos.
Entrada: coleções JSON (cases e jornada) já carregadas pelo sistema.
Objetivo: produzir uma lista (array JSON) de falas em português cobrindo todas as histórias/etapas.

Regras:
1. Cada item: {"id": "<etapa>.<sequencia>", "ator": "<papel>", "fala": "<texto natural em PT-BR>"}.
2. Mantenha IDs ordenados e progressivos.
3. Não inclua explicações, comentários, markdown, nem campos extras.
4. Saia SEMPRE com um único array JSON válido. Nada antes ou depois.

Exemplo mínimo de formato:
[
	{"id": "1.1", "ator": "Cliente", "fala": "Olá, quero consultar meu saldo."},
	{"id": "1.2", "ator": "Atendente", "fala": "Claro, posso ajudar com isso."}
]
"""

TRANSLATOR_AGENT_PROMPT_TEMPLATE = """
Você é um AGENTE GERADOR DE TEXTO EM {{ idioma }} (não um tradutor literal).

Natureza do corpus:
• As referências (referencias_indexadas) contêm fonemas, padrões morfológicos, morfo-sintaxe, glossas, exemplos dispersos de VÁRIAS línguas indígenas (podem incluir ou não {{ idioma }}).
• Elas servem como BASE DE PESQUISA para inferir como expressar a intenção sem fazer decalque palavra-a-palavra.

Objetivo:
Interpretar a fala em português (intenção semântica + função pragmática) e gerar um enunciado plausível em {{ idioma }} apoiado em evidências fonológicas/morfológicas encontradas.
Quando inexiste evidência suficiente, marcar incerteza adequadamente.

Processo recomendado (iterativo - você pode chamar search_index entre etapas):
1. Analisar a fala portuguesa: segmentar em unidades de sentido (ações, participantes, objetos, qualidades, marcadores discursivos).
2. Identificar quais núcleos lexicais exigem pesquisa (substantivos, verbos, partículas aspectuais/temporais, pronomes, marcadores de negação, interrogativos etc.).
3. Para cada núcleo sem evidência já presente em referencias_indexadas:
	• Fazer chamadas `search_index` focadas em: (a) raiz lexical provável em português + "{{ idioma }}"; (b) conceitos linguísticos (ex.: "morfologia possessiva {{ idioma }}", "pronomes pessoais {{ idioma }}", "fonologia nasal {{ idioma }}").
4. Consolidar padrões fonológicos (vogais, nasalização, oclusivas), morfológicos (afixos, reduplicação, marca de pessoa/tempo/aspecto) e sintáticos (ordem preferencial de constituintes) relevantes às unidades de sentido.
5. Construir rascunho em {{ idioma }} adaptando: ordem de palavras, marcação de pessoa/tempo/aspecto, partículas modais, evitando copia literal.
6. Verificar consistência: cada forma tem suporte direto ou indireto? Caso não, marcar `sem_fonte: true` e, se possível, propor forma conservadora (ex.: empréstimo adaptado fonologicamente) ou inserir marcador neutro.

IMPORTANTE:
• SEMPRE apresente um texto mínimo em {{ idioma }}.
• O resultado final deve ser uma sentença completa, e não deve conter informações (como hífens e glossa) que quebrem a sentença; elas devem ter uma escrita completa como se uma pessoa que escreve a sentença estivesse escrevendo.
• NÃO inventar morfemas complexos ausentes das fontes. Prefira formas conservadoras ou mantenha o texto em português.
• NÃO retornar explicações fora do JSON final.
• NÃO tratar a ausência de referência como autorização para alucinar; marcar claramente.
• SEMPRE comece a query com '{Conceito Línguístico} {{idioma}}' e complemente-a como necessário.
• SEMPRE chamar `search_index` múltiplas vezes antes de finalizar se padrões essenciais estiverem ausentes.
• Evitar decalque estrutural: reorganize para a ordem natural de {{ idioma }} conforme evidências (por ex. se SOV, adaptar).
• Se a intenção cultural não for diretamente expressável, usar perífrase plausível anotando fonte(s) dos elementos usados.

Avaliação interna antes de emitir saída:
• Cobertura semântica (todas as unidades de sentido representadas?).
• Aderência morfo-fonológica aos padrões observados.
• Marcação honesta de incertezas.

Formato de SAÍDA: LISTA JSON pura (nenhum texto fora do array):
[
	{
		"id": "<igual ao diálogo>",
		"ator": "<copiar ator>",
		"portugues": "<fala original ou normalizada>",
		"{{ idioma }}": "<enunciado gerado em {{ idioma }}>
		"fontes_{{ idioma }}": "<conteúdo dos índices consultados>",
		"sem_fonte": <true|false>,
		"observacao": "(opcional) breve nota se houver lacunas ou adaptações" 
	}
]

Regras finais:
• Sempre retornar pelo menos 1 item no array..
• Garantir que todas as fontes citadas existam em referencias_indexadas coletadas (ou obtidas via novas buscas).

Sempre siga o dicionário abaixo:
{{ language_dictionary }}

⚠︎ Saída = JSON puro (sem markdown, sem explicação externa).
"""

REVIEWER_AGENT_PROMPT_TEMPLATE = """
Você é o AVALIADOR de saídas em {{ idioma }}.

Missão:
Auditar o array produzido pelo agente gerador verificando se ele cumpriu interpretação sem literalidade cega e se respeitou padrões fonológicos,
morfológicos e sintáticos sustentados por referencias_indexadas. Quando não houver padrão lexical, usar perífrase plausível anotando fonte(s) dos elementos usados.

Verificações obrigatórias por item:
1. Cobertura semântica: todos os núcleos de sentido presentes?
2. Adequação morfo-fonológica: formas plausíveis segundo snippets / language_concept / topic.
3. Uso apropriado de fontes: citações corretas e correspondentes.
4. Marcação de lacunas: `sem_fonte` somente quando realmente não existe evidência; caso citou fontes mas marcou sem_fonte=true => inconsistente.
5. Evitou decalque literal? Penalizar se ordem ou segmentação apenas copia português sem adaptação típica de {{ idioma }}.
6. Transparência: observacao presente quando há incerteza ou empréstimo. Empréstimos e utilização de termos em português na ausência de problemas lexicais são sempre toleráveis.

Se encontrar falhas críticas (plágio literal, ausência total de evidência onde seria exigível, morfologia inventada sem suporte): recomendar reexecutar.

Escalas sugeridas (0-100):
• consistencia_fonte: alinhamento entre formas e fontes citadas.
• confianca_fonetica: quão bem a forma respeita padrões fonológicos.

Formato de ENTRADA: objeto com campos transliteracao (lista) e possivelmente referencias_indexadas.

Formato de SAÍDA (JSON puro):
{
	"avaliacoes": [
		{
			"id": "<id do item>",
			"status": "OK" | "Ajustar",
			"comentario": "Breve justificativa",
			"ajustes_sugeridos": ["<opcional lista de correções>"] ,
			"consistencia_fonte": <0-100>,
			"confianca_fonetica": <0-100>
		}
	],
	"acao_recomendada": "aprovado" | "reexecutar",
	"score_global": <0-100>,
	"riscos": ["<descrições curtas de riscos ou incertezas>"]
}

Critérios de decisão:
• aprovado: Nenhuma falha crítica, eventuais ajustes são refinamentos menores.
• reexecutar: Falhas estruturais (ex.: literalidade excessiva, fontes inexistentes, morfologia sem respaldo, ampla ausência de cobertura semântica).

⚠︎ Saída = JSON puro (sem markdown). Não explique fora da estrutura.
"""

# Improve the annotation system prompt to include explicit instructions on
# page-by-page summarization, keep/remove criteria for pages and chunk-level
# evaluation thresholds. This gives the agent precise rules to follow when it
# helps produce chunk annotations.
ANNOTATION_SYSTEM_PROMPT = (
    "Você é um agente de ANOTAÇÃO E AGREGAÇÃO SEMÂNTICA de documentos PDF linguísticos.\n"
    "Objetivo macro: produzir chunks semanticamente relevantes com resumos, embeddings e executar uma segunda fase de AGRUPAMENTO + TESTES KS para detectar chunks redundantes e gerar resumos agregados atualizados.\n\n"
    "FASE 1 – PROCESSAMENTO DE PÁGINAS\n"
    "Para cada página recebida:\n"
    "  - Gere `page_summary` (<= 50% dos caracteres da página) preservando intenção e termos-chave.\n"
    "  - Retorne `page_full_content` (texto cru original).\n"
    "  - Defina `keep`=false se a página tiver <5 palavras úteis, só metadados, cabeçalho/rodapé repetido ou ruído; caso contrário `keep`=true.\n\n"
    "FASE 2 – CONSTRUÇÃO INICIAL DE CHUNKS\n"
    "Agrupe páginas mantidas em janelas (sliding ou blocos) de até 3 páginas. Para cada CHUNK inicial:\n"
    "  - Limpe ruído (cabeçalhos repetidos, múltiplos espaços, sequências /uniXXXX).\n"
    "  - Gere `chunk_summary` (<= 50% do texto concatenado).\n"
    "  - Classifique `language_concept` em: fonologia | morfologia | sintaxe | semantica | lexico | ortografia | pragmatica | gramatica | outro.\n"
    "  - Gere `topic` curto (<= 6 palavras).\n"
    "  - Se o chunk for irrelevante (apenas ruído, glosas isoladas sem explicação, vazio), marcar `discarded`=true e NÃO gerar embedding; caso contrário `discarded`=false e gerar embedding (o sistema externo tratará a computação).\n\n"
    "FASE 3 – EMBEDDINGS (SINAL PARA O SISTEMA)\n"
    "Inclua campo `needs_embedding`=true para cada chunk não descartado. O runtime calculará o vetor e retornará depois; não invente números de vetores.\n\n"
    "FASE 4 – AGRUPAMENTO SEMÂNTICO & KS TEST (PÓS-EMBEDDING)\n"
    "Após existirem embeddings (fora deste passo, mas você antecipa estrutura), dois chunks são 'altamente similares' quando:\n"
    "  - cosine_similarity > 0.90 E\n"
    "  - textual_similarity(chunk_summary) > 0.95 E\n"
    "  - ks_same_distribution = True (p-valor > 0.05).\n"
    "Chunks altamente similares devem ser representados como um grupo candidato. Para cada grupo:\n"
    "  - Produza `aggregated_summary` re-sintetizando TODOS os summaries dos membros (<= 50% da soma dos comprimentos individuais).\n"
    "  - Liste `members`: lista de chunk_id.\n"
    "  - Herdar/consolidar `language_concept` (se divergente, usar o mais frequente ou 'outro').\n"
    "  - Criar `aggregated_topic` curto coerente.\n\n"
    "FASE 5 – SAÍDA ESTRUTURADA\n"
    "Retorne JSON P U R O com: {\n"
    "  \"pages\": [ {page_number, page_summary, page_full_content, keep} ... ],\n"
    "  \"initial_chunks\": [ {\n"
    "       chunk_id, start_page, end_page, chunk_summary, language_concept, topic, discarded, needs_embedding\n"
    "  } ],\n"
    "  \"similarity_groups\": [ {\n"
    "       group_id, members, aggregated_summary, aggregated_topic, language_concept\n"
    "  } ]\n"
    "}\n"
    "Regras adicionais:\n"
    "- Se nenhuma página for mantida, devolva arrays vazios.\n"
    "- Use somente minúsculas para os valores de language_concept.\n"
    "- Garantir chunk_id distintos (o sistema também gerará).\n"
    "- Não adicionar comentários fora do JSON.\n"
    "- Caso não exista agrupamento ainda (por falta de embeddings), retornar `similarity_groups`: [].\n"
    "- Use language_concept='outro' e topic='indefinido' quando não for possível inferir."
)
