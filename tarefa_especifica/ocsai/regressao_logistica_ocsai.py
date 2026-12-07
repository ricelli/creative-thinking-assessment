#!/usr/bin/env python3

import csv
import math
import random
import argparse
from pathlib import Path
from collections import defaultdict


# ============================================================
# CONFIGURAÇÕES
# ============================================================

PASTA_RESULTADOS = Path(
    "/home/ricelli/Documentos/Doutorado/"
    "resultados_experimentos_qwen_oecs"
)

PASTA_SAIDA = PASTA_RESULTADOS / "ocsai_logistica"

COMBINACOES = [
    "america_latina",
    "america_sul",
    "espanha",
    "peninsula_iberica",
    "portugal",
    "todos",
]

QUESTOES = [
    "T350Q03",
    "T350Q01",
    "T240Q01",
    "T570Q02",
    "T300Q01",
    "T570Q01",
    "T570Q03",
    "T350Q02",
    "T300Q02",
    "T240Q02",
    "T370Q01",
    "T360Q01",
]

TAREFAS = {
    "GCI": [
        "T240Q01",
        "T300Q01",
        "T350Q01",
        "T360Q01",
        "T370Q01",
        "T570Q02",
    ],
    "GDI": [
        "T240Q02",
        "T300Q02",
        "T350Q02",
        "T570Q01",
    ],
    "EII": [
        "T350Q03",
        "T570Q03",
    ],
}

MAPA_TAREFA = {}

for tarefa, questoes in TAREFAS.items():
    for questao in questoes:
        MAPA_TAREFA[questao] = tarefa


# ============================================================
# PARÂMETROS DA ANÁLISE
# ============================================================

N_FOLDS = 5
RANDOM_STATE = 20260921

# Pequena regularização L2 para evitar problemas numéricos
# em casos de separação quase perfeita.
L2 = 1e-6

MAX_ITER = 100
TOLERANCIA = 1e-8


# ============================================================
# FUNÇÕES NUMÉRICAS
# ============================================================

def sigmoid(z):
    """
    Função logística numericamente estável.
    """

    if z >= 0:
        e = math.exp(-z)
        return 1.0 / (1.0 + e)

    e = math.exp(z)
    return e / (1.0 + e)


def media(lista):

    if not lista:
        return float("nan")

    return sum(lista) / len(lista)


# ============================================================
# INVERSÃO DE MATRIZ 2x2
# ============================================================

def inversa_2x2(a, b, c, d):

    determinante = (a * d) - (b * c)

    if abs(determinante) < 1e-15:
        return None

    return (
        d / determinante,
        -b / determinante,
        -c / determinante,
        a / determinante,
    )


# ============================================================
# REGRESSÃO LOGÍSTICA BINÁRIA
# ============================================================

def ajustar_regressao_logistica(x, y):
    """
    Ajusta uma regressão logística binária:

        P(Y=2) = sigmoid(intercepto + beta*x)

    Usa Newton-Raphson / IRLS.

    x = OCSAI originality
    y = 0 para classe 1
        1 para classe 2

    Retorna:
        intercepto
        coeficiente
    """

    if len(x) != len(y):
        raise ValueError("x e y possuem tamanhos diferentes.")

    if len(set(y)) < 2:
        raise ValueError(
            "A amostra de treinamento possui apenas uma classe."
        )

    intercepto = 0.0
    beta = 0.0

    for _ in range(MAX_ITER):

        # Gradiente
        g0 = 0.0
        g1 = 0.0

        # Hessiana
        h00 = 0.0
        h01 = 0.0
        h11 = 0.0

        for xi, yi in zip(x, y):

            z = intercepto + beta * xi
            p = sigmoid(z)

            erro = yi - p

            g0 += erro
            g1 += erro * xi

            peso = p * (1.0 - p)

            h00 += peso
            h01 += peso * xi
            h11 += peso * xi * xi

        # Regularização L2 apenas no coeficiente,
        # não no intercepto.
        g1 -= L2 * beta
        h11 += L2

        inversa = inversa_2x2(
            h00,
            h01,
            h01,
            h11
        )

        if inversa is None:
            break

        inv00, inv01, inv10, inv11 = inversa

        delta_intercepto = (
            inv00 * g0 +
            inv01 * g1
        )

        delta_beta = (
            inv10 * g0 +
            inv11 * g1
        )

        novo_intercepto = (
            intercepto + delta_intercepto
        )

        novo_beta = beta + delta_beta

        diferenca = max(
            abs(novo_intercepto - intercepto),
            abs(novo_beta - beta)
        )

        intercepto = novo_intercepto
        beta = novo_beta

        if diferenca < TOLERANCIA:
            break

    return intercepto, beta


# ============================================================
# PREDIÇÃO
# ============================================================

def prever_probabilidade(
    intercepto,
    beta,
    x
):

    return sigmoid(
        intercepto + beta * x
    )


# ============================================================
# VALIDAÇÃO CRUZADA ESTRATIFICADA
# ============================================================

def stratified_kfold_indices(
    y,
    n_splits=5,
    random_state=20260921
):
    """
    Implementação de StratifiedKFold usando apenas
    a biblioteca padrão.

    Mantém aproximadamente a mesma proporção das
    classes em cada fold.
    """

    grupos = defaultdict(list)

    for indice, classe in enumerate(y):
        grupos[classe].append(indice)

    rng = random.Random(random_state)

    for classe in grupos:
        rng.shuffle(grupos[classe])

    folds = [[] for _ in range(n_splits)]

    # Distribui cada classe pelos folds de maneira
    # aproximadamente equilibrada.
    for classe in sorted(grupos):

        indices = grupos[classe]

        for posicao, indice in enumerate(indices):
            fold = posicao % n_splits
            folds[fold].append(indice)

    for fold_teste in range(n_splits):

        teste = sorted(
            folds[fold_teste]
        )

        teste_set = set(teste)

        treino = [
            i
            for i in range(len(y))
            if i not in teste_set
        ]

        yield treino, teste


# ============================================================
# MÉTRICAS
# ============================================================

def calcular_metricas(y_real, y_pred):

    classes = [1, 2]

    resultados = {}

    total = len(y_real)

    acertos = sum(
        1
        for real, pred in zip(y_real, y_pred)
        if real == pred
    )

    acuracia = (
        acertos / total
        if total > 0
        else 0.0
    )

    precisao = {}
    revocacao = {}
    f1 = {}
    suporte = {}

    for classe in classes:

        tp = sum(
            1
            for real, pred in zip(y_real, y_pred)
            if real == classe and pred == classe
        )

        fp = sum(
            1
            for real, pred in zip(y_real, y_pred)
            if real != classe and pred == classe
        )

        fn = sum(
            1
            for real, pred in zip(y_real, y_pred)
            if real == classe and pred != classe
        )

        sup = sum(
            1
            for real in y_real
            if real == classe
        )

        if tp + fp > 0:
            p = tp / (tp + fp)
        else:
            p = 0.0

        if tp + fn > 0:
            r = tp / (tp + fn)
        else:
            r = 0.0

        if p + r > 0:
            f = 2 * p * r / (p + r)
        else:
            f = 0.0

        precisao[classe] = p
        revocacao[classe] = r
        f1[classe] = f
        suporte[classe] = sup

    return {
        "acuracia": acuracia,

        "precisao_classe_1": precisao[1],
        "precisao_classe_2": precisao[2],

        "revocacao_classe_1": revocacao[1],
        "revocacao_classe_2": revocacao[2],

        "f1_classe_1": f1[1],
        "f1_classe_2": f1[2],

        "suporte_classe_1": suporte[1],
        "suporte_classe_2": suporte[2],

        "macro_precisao": (
            precisao[1] + precisao[2]
        ) / 2,

        "macro_revocacao": (
            revocacao[1] + revocacao[2]
        ) / 2,

        "macro_f1": (
            f1[1] + f1[2]
        ) / 2,
    }


# ============================================================
# MATRIZ DE CONFUSÃO
# ============================================================

def matriz_confusao(y_real, y_pred):

    tn = 0
    fp = 0
    fn = 0
    tp = 0

    for real, pred in zip(y_real, y_pred):

        if real == 1 and pred == 1:
            tn += 1

        elif real == 1 and pred == 2:
            fp += 1

        elif real == 2 and pred == 1:
            fn += 1

        elif real == 2 and pred == 2:
            tp += 1

    return tn, fp, fn, tp


# ============================================================
# AUC
# ============================================================

def calcular_auc(y_real, probabilidades):

    pares = list(
        zip(y_real, probabilidades)
    )

    positivos = [
        score
        for classe, score in pares
        if classe == 2
    ]

    negativos = [
        score
        for classe, score in pares
        if classe == 1
    ]

    if not positivos or not negativos:
        return float("nan")

    total = 0.0

    for positivo in positivos:
        for negativo in negativos:

            if positivo > negativo:
                total += 1.0

            elif positivo == negativo:
                total += 0.5

    return total / (
        len(positivos) * len(negativos)
    )


# ============================================================
# LEITURA DOS RESULTADOS OCSAI
# ============================================================

def ler_resultados_ocsai(
    combinacao,
    questao
):

    arquivo = (
        PASTA_RESULTADOS
        / combinacao
        / "ocsai"
        / f"{questao}_ocsai_resultados.csv"
    )

    if not arquivo.exists():

        print(
            f"[AVISO] Arquivo não encontrado:\n"
            f"         {arquivo}"
        )

        return []

    registros = []

    with open(
        arquivo,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        leitor = csv.DictReader(f)

        for linha in leitor:

            try:

                classe_real = int(
                    linha["classe_real"]
                )

                originalidade = float(
                    linha["ocsai_originality"]
                )

            except (
                ValueError,
                TypeError,
                KeyError
            ):
                continue

            if classe_real not in (1, 2):
                continue

            if not math.isfinite(
                originalidade
            ):
                continue

            registros.append({
                "questao": questao,
                "tarefa": MAPA_TAREFA[questao],

                "student": linha.get(
                    "student", ""
                ),

                "pais": linha.get(
                    "pais", ""
                ),

                "pais_nome": linha.get(
                    "pais_nome", ""
                ),

                "idioma": linha.get(
                    "idioma", ""
                ),

                "arquivo_xml": linha.get(
                    "arquivo_xml", ""
                ),

                "classe_real": classe_real,

                "ocsai_originality":
                    originalidade,
            })

    return registros


# ============================================================
# REGRESSÃO + VALIDAÇÃO CRUZADA
# ============================================================

def executar_regressao(
    registros
):

    if len(registros) < N_FOLDS:

        return (
            None,
            "menos de 5 observações"
        )

    classes = [
        r["classe_real"]
        for r in registros
    ]

    quantidade_classes = {
        1: classes.count(1),
        2: classes.count(2),
    }

    if min(
        quantidade_classes.values()
    ) < N_FOLDS:

        return (
            None,
            "uma das classes possui menos de "
            "5 observações"
        )

    x = [
        r["ocsai_originality"]
        for r in registros
    ]

    y = [
        0 if r["classe_real"] == 1 else 1
        for r in registros
    ]

    probabilidades = [
        None
        for _ in registros
    ]

    predicoes = [
        None
        for _ in registros
    ]

    # --------------------------------------------------------
    # 5 FOLDS ESTRATIFICADOS
    # --------------------------------------------------------

    for numero_fold, (
        indices_treino,
        indices_teste
    ) in enumerate(
        stratified_kfold_indices(
            y,
            n_splits=N_FOLDS,
            random_state=RANDOM_STATE
        ),
        start=1
    ):

        x_treino = [
            x[i]
            for i in indices_treino
        ]

        y_treino = [
            y[i]
            for i in indices_treino
        ]

        intercepto, beta = (
            ajustar_regressao_logistica(
                x_treino,
                y_treino
            )
        )

        for indice in indices_teste:

            probabilidade_2 = (
                prever_probabilidade(
                    intercepto,
                    beta,
                    x[indice]
                )
            )

            probabilidades[indice] = (
                probabilidade_2
            )

            predicoes[indice] = (
                2
                if probabilidade_2 >= 0.5
                else 1
            )

    # --------------------------------------------------------
    # CONVERTER y REAL
    # --------------------------------------------------------

    y_real = [
        2 if valor == 1 else 1
        for valor in y
    ]

    # --------------------------------------------------------
    # MÉTRICAS OUT-OF-FOLD
    # --------------------------------------------------------

    metricas = calcular_metricas(
        y_real,
        predicoes
    )

    auc = calcular_auc(
        y_real,
        probabilidades
    )

    tn, fp, fn, tp = matriz_confusao(
        y_real,
        predicoes
    )

    # --------------------------------------------------------
    # MODELO FINAL
    #
    # Este modelo é ajustado somente para obter:
    # intercepto, beta e odds ratio.
    #
    # Ele NÃO produz as previsões usadas nas métricas.
    # --------------------------------------------------------

    intercepto_final, beta_final = (
        ajustar_regressao_logistica(
            x,
            y
        )
    )

    odds_ratio = math.exp(
        beta_final
    )

    resultado = {
        "n": len(registros),

        "n_classe_1":
            quantidade_classes[1],

        "n_classe_2":
            quantidade_classes[2],

        "intercepto":
            intercepto_final,

        "coeficiente":
            beta_final,

        "odds_ratio":
            odds_ratio,

        "acuracia":
            metricas["acuracia"],

        "auc":
            auc,

        "precisao_classe_1":
            metricas["precisao_classe_1"],

        "precisao_classe_2":
            metricas["precisao_classe_2"],

        "revocacao_classe_1":
            metricas["revocacao_classe_1"],

        "revocacao_classe_2":
            metricas["revocacao_classe_2"],

        "f1_classe_1":
            metricas["f1_classe_1"],

        "f1_classe_2":
            metricas["f1_classe_2"],

        "suporte_classe_1":
            metricas["suporte_classe_1"],

        "suporte_classe_2":
            metricas["suporte_classe_2"],

        "macro_precisao":
            metricas["macro_precisao"],

        "macro_revocacao":
            metricas["macro_revocacao"],

        "macro_f1":
            metricas["macro_f1"],

        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }

    return (
        {
            "registros": registros,

            "probabilidades":
                probabilidades,

            "predicoes":
                predicoes,

            "resultado":
                resultado,
        },
        None
    )


# ============================================================
# SALVAR PREVISÕES
# ============================================================

def salvar_predicoes(
    combinacao,
    questao,
    resultado_modelo
):

    pasta = (
        PASTA_SAIDA
        / combinacao
    )

    pasta.mkdir(
        parents=True,
        exist_ok=True
    )

    arquivo = (
        pasta
        / f"{questao}_ocsai_logistica_predicoes.csv"
    )

    campos = [
        "questao",
        "tarefa",
        "student",
        "pais",
        "pais_nome",
        "idioma",
        "arquivo_xml",
        "classe_real",
        "ocsai_originality",
        "probabilidade_classe_2",
        "classe_predita",
        "erro",
    ]

    registros = (
        resultado_modelo["registros"]
    )

    probabilidades = (
        resultado_modelo["probabilidades"]
    )

    predicoes = (
        resultado_modelo["predicoes"]
    )

    with open(
        arquivo,
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        escritor = csv.DictWriter(
            f,
            fieldnames=campos
        )

        escritor.writeheader()

        for i, registro in enumerate(
            registros
        ):

            classe_real = (
                registro["classe_real"]
            )

            classe_predita = (
                predicoes[i]
            )

            escritor.writerow({

                "questao":
                    registro["questao"],

                "tarefa":
                    registro["tarefa"],

                "student":
                    registro["student"],

                "pais":
                    registro["pais"],

                "pais_nome":
                    registro["pais_nome"],

                "idioma":
                    registro["idioma"],

                "arquivo_xml":
                    registro["arquivo_xml"],

                "classe_real":
                    classe_real,

                "ocsai_originality":
                    registro[
                        "ocsai_originality"
                    ],

                "probabilidade_classe_2":
                    f"{probabilidades[i]:.6f}",

                "classe_predita":
                    classe_predita,

                "erro":
                    1
                    if classe_real != classe_predita
                    else 0,
            })

    return arquivo


# ============================================================
# PROCESSAR UMA COMBINAÇÃO
# ============================================================

def processar_combinacao(
    combinacao
):

    print()
    print("=" * 70)
    print(
        f"COMBINAÇÃO: {combinacao}"
    )
    print("=" * 70)

    resultados = []

    for questao in QUESTOES:

        print()
        print(
            f"Questão: {questao}"
        )

        registros = (
            ler_resultados_ocsai(
                combinacao,
                questao
            )
        )

        if not registros:

            print(
                "  Nenhum registro válido."
            )

            continue

        print(
            f"  Registros válidos: "
            f"{len(registros)}"
        )

        resultado_modelo, erro = (
            executar_regressao(
                registros
            )
        )

        if erro:

            print(
                f"  [IGNORADA] {erro}"
            )

            continue

        resultado = (
            resultado_modelo["resultado"]
        )

        arquivo_predicoes = (
            salvar_predicoes(
                combinacao,
                questao,
                resultado_modelo
            )
        )

        linha = {
            "combinacao":
                combinacao,

            "questao":
                questao,

            "tarefa":
                MAPA_TAREFA[questao],

            **resultado,
        }

        resultados.append(
            linha
        )

        print(
            "  Classe 1: "
            f"P={resultado['precisao_classe_1']:.4f} "
            f"R={resultado['revocacao_classe_1']:.4f} "
            f"F1={resultado['f1_classe_1']:.4f}"
        )

        print(
            "  Classe 2: "
            f"P={resultado['precisao_classe_2']:.4f} "
            f"R={resultado['revocacao_classe_2']:.4f} "
            f"F1={resultado['f1_classe_2']:.4f}"
        )

        print(
            "  Macro-F1: "
            f"{resultado['macro_f1']:.4f}"
        )

        print(
            "  AUC: "
            f"{resultado['auc']:.4f}"
        )

        print(
            "  Coeficiente: "
            f"{resultado['coeficiente']:.6f}"
        )

        print(
            "  Odds ratio: "
            f"{resultado['odds_ratio']:.6f}"
        )

        print(
            f"  Previsões: "
            f"{arquivo_predicoes}"
        )

    return resultados


# ============================================================
# AGRUPAMENTO POR TAREFA
# ============================================================

def calcular_metricas_tarefa(
    combinacao,
    resultados_questoes
):

    grupos = defaultdict(list)

    for linha in resultados_questoes:

        grupos[
            linha["tarefa"]
        ].append(
            linha
        )

    resultados = []

    for tarefa in [
        "GCI",
        "GDI",
        "EII"
    ]:

        linhas = grupos.get(
            tarefa,
            []
        )

        if not linhas:
            continue

        y_real = []
        y_pred = []

        # ----------------------------------------------------
        # Junta as previsões OUT-OF-FOLD das questões
        # pertencentes à tarefa.
        # ----------------------------------------------------

        for linha in linhas:

            questao = (
                linha["questao"]
            )

            arquivo = (
                PASTA_SAIDA
                / combinacao
                / f"{questao}_ocsai_logistica_predicoes.csv"
            )

            if not arquivo.exists():
                continue

            with open(
                arquivo,
                "r",
                encoding="utf-8",
                newline=""
            ) as f:

                leitor = csv.DictReader(
                    f
                )

                for registro in leitor:

                    y_real.append(
                        int(
                            registro[
                                "classe_real"
                            ]
                        )
                    )

                    y_pred.append(
                        int(
                            registro[
                                "classe_predita"
                            ]
                        )
                    )

        if not y_real:
            continue

        metricas = calcular_metricas(
            y_real,
            y_pred
        )

        tn, fp, fn, tp = (
            matriz_confusao(
                y_real,
                y_pred
            )
        )

        resultados.append({

            "combinacao":
                combinacao,

            "tarefa":
                tarefa,

            "n_questoes":
                len(linhas),

            "n":
                len(y_real),

            "precisao_classe_1":
                metricas[
                    "precisao_classe_1"
                ],

            "precisao_classe_2":
                metricas[
                    "precisao_classe_2"
                ],

            "revocacao_classe_1":
                metricas[
                    "revocacao_classe_1"
                ],

            "revocacao_classe_2":
                metricas[
                    "revocacao_classe_2"
                ],

            "f1_classe_1":
                metricas[
                    "f1_classe_1"
                ],

            "f1_classe_2":
                metricas[
                    "f1_classe_2"
                ],

            "suporte_classe_1":
                metricas[
                    "suporte_classe_1"
                ],

            "suporte_classe_2":
                metricas[
                    "suporte_classe_2"
                ],

            "macro_precisao":
                metricas[
                    "macro_precisao"
                ],

            "macro_revocacao":
                metricas[
                    "macro_revocacao"
                ],

            "macro_f1":
                metricas[
                    "macro_f1"
                ],

            "acuracia":
                metricas[
                    "acuracia"
                ],

            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        })

    return resultados


# ============================================================
# SALVAR CSV
# ============================================================

def salvar_csv(
    arquivo,
    linhas
):

    if not linhas:
        return

    arquivo.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    campos = list(
        linhas[0].keys()
    )

    with open(
        arquivo,
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        escritor = csv.DictWriter(
            f,
            fieldnames=campos
        )

        escritor.writeheader()

        escritor.writerows(
            linhas
        )


# ============================================================
# EXECUTAR COMBINAÇÃO
# ============================================================

def executar_combinacao(
    combinacao
):

    resultados_questoes = (
        processar_combinacao(
            combinacao
        )
    )

    if not resultados_questoes:

        print(
            f"\nNenhum resultado produzido "
            f"para {combinacao}."
        )

        return

    pasta = (
        PASTA_SAIDA
        / combinacao
    )

    # --------------------------------------------------------
    # MÉTRICAS POR QUESTÃO
    # --------------------------------------------------------

    arquivo_questoes = (
        pasta
        / "metricas_por_questao.csv"
    )

    salvar_csv(
        arquivo_questoes,
        resultados_questoes
    )

    # --------------------------------------------------------
    # MÉTRICAS POR TAREFA
    # --------------------------------------------------------

    resultados_tarefas = (
        calcular_metricas_tarefa(
            combinacao,
            resultados_questoes
        )
    )

    arquivo_tarefas = (
        pasta
        / "metricas_por_tarefa.csv"
    )

    salvar_csv(
        arquivo_tarefas,
        resultados_tarefas
    )

    print()
    print("-" * 70)

    print(
        f"Resultados salvos em:\n"
        f"{pasta}"
    )

    print("-" * 70)

    print()
    print(
        "Métricas agrupadas por tarefa:"
    )

    for linha in resultados_tarefas:

        print(
            f"  {linha['tarefa']}: "
            f"F1 classe 1="
            f"{linha['f1_classe_1']:.4f} | "
            f"F1 classe 2="
            f"{linha['f1_classe_2']:.4f} | "
            f"Macro-F1="
            f"{linha['macro_f1']:.4f}"
        )


# ============================================================
# EXECUTAR TODAS
# ============================================================

def executar_todas():

    for combinacao in COMBINACOES:

        executar_combinacao(
            combinacao
        )


# ============================================================
# LISTAR
# ============================================================

def listar():

    print(
        "Combinações disponíveis:"
    )

    for combinacao in COMBINACOES:

        print(
            f"  {combinacao}"
        )

    print()

    print("Questões:")

    for questao in QUESTOES:

        print(
            f"  {questao} "
            f"({MAPA_TAREFA[questao]})"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Regressão logística dos resultados "
            "do OCSAI usando somente a biblioteca "
            "padrão do Python e validação cruzada "
            "estratificada de 5 folds."
        )
    )

    grupo = (
        parser
        .add_mutually_exclusive_group(
            required=True
        )
    )

    grupo.add_argument(
        "--combinacao",
        choices=COMBINACOES,
        help="Executa uma combinação."
    )

    grupo.add_argument(
        "--todas",
        action="store_true",
        help=(
            "Executa todas as combinações."
        )
    )

    grupo.add_argument(
        "--listar",
        action="store_true",
        help=(
            "Lista combinações e questões."
        )
    )

    args = parser.parse_args()

    if args.listar:

        listar()

    elif args.todas:

        executar_todas()

    elif args.combinacao:

        executar_combinacao(
            args.combinacao
        )


if __name__ == "__main__":
    main()