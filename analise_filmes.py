# ==============================================================================
# PROJETO DE ANÁLISE DE DADOS - TMDB 5000 MOVIE DATASET
# ==============================================================================

# ------------------------------------------------------------------------------
# 1. IMPORTAÇÃO DAS BIBLIOTECAS
# ------------------------------------------------------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import ast # Usada para converter strings em código Python (listas/dicionários)

print("Bibliotecas importadas com sucesso.")

# ------------------------------------------------------------------------------
# 2. FUNÇÕES AUXILIARES (PARA LIMPEZA DE DADOS)
# ------------------------------------------------------------------------------

# Função para extrair os nomes de colunas que contêm JSON
def extrair_nomes(coluna_json):
    """
    Converte uma string formatada como JSON (lista de dicionários)
    e extrai o valor da chave 'name' de cada dicionário.
    """
    if pd.isna(coluna_json):
        return []
    try:
        lista = ast.literal_eval(coluna_json)
        return [item['name'] for item in lista]
    except (ValueError, SyntaxError):
        return []

# Função para extrair o nome do diretor da coluna 'crew'
def extrair_diretor(coluna_json):
    """
    Converte a string da coluna 'crew' e extrai o nome do diretor.
    """
    if pd.isna(coluna_json):
        return np.nan
    try:
        lista = ast.literal_eval(coluna_json)
        for item in lista:
            if item.get('job') == 'Director':
                return item['name']
        return np.nan
    except (ValueError, SyntaxError):
        return np.nan

# ------------------------------------------------------------------------------
# 3. CARREGAMENTO E PREPARAÇÃO DOS DADOS (ETL)
# ------------------------------------------------------------------------------

# Carregando os datasets
try:
    movies = pd.read_csv('tmdb_5000_movies.csv')
    credits = pd.read_csv('tmdb_5000_credits.csv')
    print("Datasets carregados com sucesso.")
except FileNotFoundError:
    print("Erro: Verifique se os arquivos 'tmdb_5000_movies.csv' e 'tmdb_5000_credits.csv' estão na mesma pasta do script.")
    exit()

# Juntando os dois dataframes
credits.rename(columns={'movie_id': 'id'}, inplace=True)
df = movies.merge(credits, on='id')
print("Dataframes combinados.")

# Aplicando as funções para limpar as colunas com JSON
print("Iniciando limpeza das colunas JSON...")
df['genres'] = df['genres'].apply(extrair_nomes)
df['keywords'] = df['keywords'].apply(extrair_nomes)
df['production_companies'] = df['production_companies'].apply(extrair_nomes)
df['director'] = df['crew'].apply(extrair_diretor)
print("Limpeza de JSON concluída.")

# Removendo colunas que não serão usadas para simplificar o dataframe
colunas_para_remover = ['homepage', 'tagline', 'overview', 'crew', 'spoken_languages', 
                        'production_countries', 'status', 'original_language', 'title_x', 'title_y']
df.drop(columns=colunas_para_remover, inplace=True, errors='ignore')

# Tratando valores nulos
df['runtime'].fillna(df['runtime'].median(), inplace=True)
df.dropna(subset=['release_date', 'director'], inplace=True) # Remove filmes sem data de lançamento ou diretor

# Convertendo 'release_date' para o formato de data e criando coluna de ano
df['release_date'] = pd.to_datetime(df['release_date'])
df['release_year'] = df['release_date'].dt.year

# Criando a coluna de lucro ('profit') e removendo filmes com orçamento ou receita zerados
df = df[(df['budget'] > 0) & (df['revenue'] > 0)]
df['profit'] = df['revenue'] - df['budget']

print("\nPreparação dos dados concluída. O dataframe final tem o formato:", df.shape)
print("Análise será realizada em", df.shape[0], "filmes.")


# ------------------------------------------------------------------------------
# 4. ANÁLISE EXPLORATÓRIA E VISUALIZAÇÃO
# ------------------------------------------------------------------------------
print("\nGerando visualizações... Cada gráfico abrirá em uma nova janela.")

# Pergunta 1: Quais os filmes mais lucrativos?
top_10_lucro = df.sort_values('profit', ascending=False).head(10)

plt.figure(figsize=(12, 8))
sns.barplot(x='profit', y='original_title', data=top_10_lucro, palette='viridis')
plt.title('Top 10 Filmes Mais Lucrativos', fontsize=16)
plt.xlabel('Lucro (em bilhões de dólares)', fontsize=12)
plt.ylabel('Filme', fontsize=12)
plt.xticks(fontsize=10)
plt.yticks(fontsize=10)
plt.tight_layout()
plt.savefig('grafico_top_10_lucro.png') # Salva o gráfico como imagem
plt.show() # Mostra o gráfico em uma nova janela

# Pergunta 2: Quais os gêneros mais comuns?
# Usamos 'explode' para transformar a lista de gêneros em linhas separadas
generos_contagem = df.explode('genres')['genres'].value_counts().head(15)

plt.figure(figsize=(12, 8))
sns.barplot(x=generos_contagem.values, y=generos_contagem.index, palette='mako')
plt.title('Top 15 Gêneros Mais Populares', fontsize=16)
plt.xlabel('Número de Filmes', fontsize=12)
plt.ylabel('Gênero', fontsize=12)
plt.tight_layout()
plt.savefig('grafico_top_15_generos.png')
#plt.show()

# Pergunta 3: Qual a correlação entre Orçamento, Receita, Lucro e Votos?
corr_df = df[['budget', 'revenue', 'profit', 'popularity', 'runtime', 'vote_average', 'vote_count']]
correlation_matrix = corr_df.corr()

plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=.5)
plt.title('Matriz de Correlação entre Variáveis Numéricas', fontsize=16)
plt.xticks(rotation=45)
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig('grafico_matriz_correlacao.png')
#plt.show()

# Pergunta 4: Quais diretores mais lucraram?
lucro_por_diretor = df.groupby('director')['profit'].sum().sort_values(ascending=False).head(10)

plt.figure(figsize=(12, 8))
sns.barplot(x=lucro_por_diretor.values, y=lucro_por_diretor.index, palette='rocket')
plt.title('Top 10 Diretores por Lucro Acumulado', fontsize=16)
plt.xlabel('Lucro Total (em dezenas de bilhões de dólares)', fontsize=12)
plt.ylabel('Diretor', fontsize=12)
plt.tight_layout()
plt.savefig('grafico_top_10_diretores_lucro.png')
#plt.show()

print("\nAnálise concluída! Os gráficos foram salvos como arquivos .png na pasta do projeto.")
print("Descomente as linhas 'plt.show()' no código para exibir os gráficos interativamente.")