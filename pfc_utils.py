"""
pfc_utils.py — funções compartilhadas pelos notebooks do PFC1
(detecção e classificação de tumores cerebrais em MRI, base do Kaggle do artigo-base).

Ficam aqui só as "peças de encanamento" (pastas, download, hash, formatos de arquivo).
O método (as tentativas e as decisões) fica visível dentro dos notebooks.

  1. Ambiente e arquivos      (pastas, semente, versões, JSON, SHA-256, registros)
  2. Base do Kaggle           (download com versão fixa, classe pela pasta)
  3. Hash perceptual D4       (não muda com giros de 90° e espelhamento)
  4. Quase-duplicatas         (pares próximos em blocos, grupos com union-find)
  5. Divisão sem vazamento    (grupos inteiros em uma partição só)
  6. Caixas e formato YOLO    (ler/escrever rótulos, zips do makesense.ai, desenhar)
  7. Métricas                 (IoU, métricas por classe, curva do limiar)
  8. Base sintética           (só para testar os notebooks sem baixar nada)
"""
import os, re, io, glob, json, time, zipfile, hashlib, random, platform, shutil
import numpy as np
import pandas as pd
from PIL import Image

SEED = 42
KAGGLE_DATASET = "mohammadhossein77/brain-tumors-dataset"
KAGGLE_VERSAO = 3                      # versão usada no projeto (a que baixamos na auditoria)
EXTENSOES_IMAGEM = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
CLASSES_TODAS = ["glioma", "meningioma", "hipofise", "normal"]


# =====================================================================
# 1. Ambiente e arquivos
# =====================================================================
def pastas(raiz):
    """Cria (se preciso) e devolve as pastas do projeto dentro da RAIZ (no Drive).
    Só arquivos pequenos ficam no Drive; as imagens são baixadas a cada sessão."""
    p = {k: os.path.join(raiz, k) for k in ("artefatos", "figuras", "anotacao", "modelos")}
    for v in p.values():
        os.makedirs(v, exist_ok=True)
    p["raiz"] = raiz
    p["trabalho"] = os.environ.get("PFC_TRABALHO", "/content/trabalho" if os.path.isdir("/content") else os.path.join(raiz, "_trabalho"))
    os.makedirs(p["trabalho"], exist_ok=True)
    return p


def fixar_seed(s=SEED):
    """Fixa todas as sementes para os resultados se repetirem."""
    random.seed(s); np.random.seed(s)
    try:
        import torch
        torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    except ImportError:
        pass


def ambiente():
    """Ficha técnica do experimento (vai para todos os registros)."""
    info = {"python": platform.python_version(), "seed": SEED, "numpy": np.__version__, "pandas": pd.__version__}
    try:
        import torch, torchvision
        info.update(torch=torch.__version__, torchvision=torchvision.__version__,
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
    except ImportError:
        pass
    try:
        import ultralytics
        info["ultralytics"] = ultralytics.__version__
    except ImportError:
        pass
    return info


def _json_padrao(o):
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return None if np.isnan(o) else float(o)
    if isinstance(o, np.bool_): return bool(o)
    if isinstance(o, np.ndarray): return o.tolist()
    return str(o)


def salvar_json(obj, caminho):
    os.makedirs(os.path.dirname(caminho) or ".", exist_ok=True)
    with open(caminho, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=_json_padrao)


def ler_json(caminho):
    with open(caminho, encoding="utf-8") as f:
        return json.load(f)


def sha256_arquivo(caminho, bloco=1 << 20):
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for b in iter(lambda: f.read(bloco), b""):
            h.update(b)
    return h.hexdigest()


def registrar(caminho, **campos):
    """Registro de experimento (o 'caderno de laboratório'), em JSON."""
    reg = {"quando": time.strftime("%Y-%m-%d %H:%M"), "ambiente": ambiente(), **campos}
    salvar_json(reg, caminho)
    return reg


def caixa_decisao(titulo, linhas):
    """Imprime a caixa 'Decisão e justificativa' que fecha cada notebook."""
    print("=" * 78)
    print("DECISÃO —", titulo)
    print("-" * 78)
    for l in linhas:
        print(" •", l)
    print("=" * 78)


# =====================================================================
# 2. Base do Kaggle (a base do artigo-base)
# =====================================================================
def baixar_kaggle(modo_teste=False, pasta_teste=None):
    """Baixa a base do Kaggle (pública, não precisa de login) com o kagglehub.
    Tenta a versão fixa do projeto; se não existir mais, usa a mais recente e avisa.
    Devolve (pasta_raiz, versao_usada). No modo teste, gera uma base sintética."""
    if modo_teste:
        return gerar_kaggle_sintetico(pasta_teste), "sintetica"
    import kagglehub
    try:
        pasta = kagglehub.dataset_download(f"{KAGGLE_DATASET}/versions/{KAGGLE_VERSAO}")
        return pasta, KAGGLE_VERSAO
    except Exception as e:
        print(f"Versão {KAGGLE_VERSAO} indisponível ({type(e).__name__}); usando a mais recente. REGISTRE ISSO.")
        pasta = kagglehub.dataset_download(KAGGLE_DATASET)
        m = re.search(r"versions[/\\](\d+)", pasta)
        return pasta, int(m.group(1)) if m else "desconhecida"


def classe_da_pasta(caminho):
    """Descobre a classe pelo nome das pastas do caminho (ex.: .../glioma_tumor/img.jpg)."""
    partes = [p.lower() for p in caminho.replace("\\", "/").split("/")[:-1]]
    for p in reversed(partes):
        if "glioma" in p: return "glioma"
        if "mening" in p: return "meningioma"
        if "pituit" in p or "hipof" in p: return "hipofise"
        if "normal" in p or "notumor" in p or "no_tumor" in p or p in ("no", "healthy"): return "normal"
    return None


def listar_imagens(raiz):
    """Todas as imagens dentro da raiz. Ignora só pastas/arquivos ocultos DENTRO da base
    (a própria base fica em ~/.cache/kagglehub, que é uma pasta oculta — essa não pode ser ignorada)."""
    saida = []
    for p in glob.glob(os.path.join(raiz, "**", "*"), recursive=True):
        rel = os.path.relpath(p, raiz).replace("\\", "/")
        if p.lower().endswith(EXTENSOES_IMAGEM) and not any(parte.startswith(".") for parte in rel.split("/")):
            saida.append(p)
    return sorted(saida)


def abrir_rgb(caminho):
    return Image.open(caminho).convert("RGB")


# =====================================================================
# 3. Hash perceptual invariante a giros e espelhamentos (grupo D4)
# =====================================================================
# As 8 versões de uma imagem: 4 giros de 90° (k = 0..3) e os mesmos 4 giros
# depois de um espelhamento esquerda-direita (k = 4..7).
def d4(a, k):
    """Aplica a transformação k (0..7) a uma matriz 2D."""
    return np.rot90(a, k % 4) if k < 4 else np.rot90(np.fliplr(a), k - 4)


def d4_ponto(x, y, k):
    """Leva um ponto normalizado (x = coluna, y = linha, de 0 a 1) para onde ele fica
    depois da transformação k (mesma convenção do np.rot90, que gira no sentido anti-horário)."""
    if k >= 4:
        x = 1.0 - x; k -= 4
    for _ in range(k):
        x, y = y, 1.0 - x
    return x, y


def d4_caixa(caixa_norm, k):
    """Transforma uma caixa normalizada [x1, y1, x2, y2] pela operação k."""
    x1, y1, x2, y2 = caixa_norm
    cantos = [d4_ponto(x, y, k) for x, y in ((x1, y1), (x2, y1), (x1, y2), (x2, y2))]
    xs, ys = [c[0] for c in cantos], [c[1] for c in cantos]
    return [min(xs), min(ys), max(xs), max(ys)]


def hash_d4(caminho, lado=16):
    """Abre a imagem em cinza, reduz para 16×16 e devolve:
    - 8 hashes de 256 bits (um por versão girada/espelhada): pixel acima da média = 1;
    - largura, altura, média e desvio das intensidades (para o inventário)."""
    im = Image.open(caminho)
    w, h = im.size
    g = im.convert("L")
    p = np.asarray(g.resize((lado, lado), Image.BILINEAR), dtype=np.float32)
    hashes = np.stack([(d4(p, k) > p.mean()).ravel() for k in range(8)])
    arr = np.asarray(g.resize((128, 128), Image.BILINEAR), dtype=np.float32)
    return hashes, w, h, float(arr.mean()), float(arr.std())


def hashear(caminhos, mostrar_a_cada=3000):
    """Hashes D4 + medidas simples de todas as imagens."""
    H, meta = [], []
    t0 = time.time()
    for i, c in enumerate(caminhos):
        hs, w, h, m, s = hash_d4(c)
        H.append(hs); meta.append((w, h, m, s))
        if mostrar_a_cada and (i + 1) % mostrar_a_cada == 0:
            print(f"  {i + 1}/{len(caminhos)} imagens ({time.time() - t0:.0f} s)", flush=True)
    return np.stack(H).astype(np.uint8), np.array(meta, dtype=np.float32)


# =====================================================================
# 4. Quase-duplicatas
# =====================================================================
def pares_proximos(H, limiar=10, bloco=256):
    """Todos os pares (i, j), i < j, cuja distância de Hamming entre QUALQUER uma das 8 versões
    de i e a versão original de j é ≤ limiar.  (H: N × 8 × 256, de 0 e 1.)

    Truque de álgebra linear: para vetores de 0 e 1,  Hamming(a, b) = |a| + |b| − 2 (a · b),
    então todas as distâncias saem de produtos de matrizes, calculados em blocos (GPU se houver).
    Devolve DataFrame com i, j, hamming e k (a versão de i que mais se parece com j)."""
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    R = torch.tensor(H[:, 0, :], dtype=torch.float32, device=dev)
    nR = R.sum(1)
    saida = []
    for ini in range(0, len(H), bloco):
        Q = torch.tensor(H[ini:ini + bloco], dtype=torch.float32, device=dev)   # b × 8 × 256
        b = Q.shape[0]
        Qf = Q.reshape(b * 8, -1)
        D = (Qf.sum(1, keepdim=True) + nR[None, :] - 2 * (Qf @ R.T)).reshape(b, 8, -1)
        dmin, kmin = D.min(1)
        idx_i = torch.arange(ini, ini + b, device=dev)[:, None]
        idx_j = torch.arange(R.shape[0], device=dev)[None, :]
        dmin = torch.where(idx_j > idx_i, dmin, torch.full_like(dmin, 999))
        ii, jj = torch.nonzero(dmin <= limiar, as_tuple=True)
        if len(ii):
            saida.append(np.stack([(ii + ini).cpu().numpy(), jj.cpu().numpy(),
                                   dmin[ii, jj].round().int().cpu().numpy(),
                                   kmin[ii, jj].cpu().numpy()], 1))
    if not saida:
        return pd.DataFrame({c: pd.Series(dtype=int) for c in ["i", "j", "hamming", "k"]})
    return pd.DataFrame(np.concatenate(saida), columns=["i", "j", "hamming", "k"]).astype(int)


class UniaoBusca:
    """Union-find: junta imagens ligadas por quase-duplicatas num grupo só (também em cadeia: A~B e B~C)."""
    def __init__(self, n): self.pai = np.arange(n)
    def achar(self, a):
        r = a
        while self.pai[r] != r: r = self.pai[r]
        while self.pai[a] != r: self.pai[a], a = r, self.pai[a]
        return r
    def unir(self, a, b):
        ra, rb = self.achar(a), self.achar(b)
        if ra != rb: self.pai[max(ra, rb)] = min(ra, rb)
    def grupos(self): return np.array([self.achar(i) for i in range(len(self.pai))])


def grupos(n, i, j):
    """Componentes conexas do grafo 'imagem ~ imagem' (A~B e B~C → A, B e C no mesmo grupo).
    Mesmo resultado do union-find, mas rápido para milhões de pares (scipy)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    i, j = np.asarray(i, dtype=np.int64), np.asarray(j, dtype=np.int64)
    g = coo_matrix((np.ones(len(i), dtype=np.int8), (i, j)), shape=(n, n))
    return connected_components(g, directed=False)[1]


def grupos_por_pares(n, pares, limiar):
    """Grupo de cada imagem usando só os pares com Hamming ≤ limiar."""
    sel = pares[pares.hamming <= limiar]
    return grupos(n, sel.i.values, sel.j.values)


# ---------------------------------------------------------------------
# Descritor de cópias SSCD (Pizzi et al., CVPR 2022): uma ResNet-50 treinada para
# reconhecer a MESMA imagem depois de zoom, recorte, giro, ruído, brilho e espelhamento,
# e separar imagens diferentes. Licença MIT. Cada imagem vira um vetor de 512 números
# com norma 1, então a semelhança entre duas imagens é um produto interno (cosseno).
# ---------------------------------------------------------------------
SSCD_URL = "https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt"


def carregar_sscd(pasta, modo_teste=False):
    if modo_teste:
        return None                                  # no teste automático usamos um descritor simples (abaixo)
    import torch
    destino = os.path.join(pasta, "sscd_disc_mixup.torchscript.pt")
    if not os.path.exists(destino):
        print("baixando o modelo SSCD (~100 MB)...", flush=True)
        torch.hub.download_url_to_file(SSCD_URL, destino)
    return torch.jit.load(destino, map_location="cpu").eval()


def _descritor_simples(itens):
    """Só para o teste automático (sem baixar o SSCD): detalhes finos da miniatura 64×64
    (imagem menos a versão borrada), na versão D4 'canônica' (a que concentra mais brilho no canto
    de cima à esquerda) — assim cópias giradas/espelhadas dão o mesmo vetor."""
    from PIL import ImageFilter
    saida = []
    for it in itens:
        im = (it if isinstance(it, Image.Image) else Image.open(it)).convert("L").resize((64, 64), Image.BILINEAR)
        p = np.asarray(im, np.float32) - np.asarray(im.filter(ImageFilter.GaussianBlur(4)), np.float32)
        versoes = [d4(p, k) for k in range(8)]
        v = versoes[int(np.argmax([x[:32, :32].sum() for x in versoes]))].ravel()
        v = v - v.mean()
        saida.append(v / (np.linalg.norm(v) + 1e-8))
    return np.stack(saida).astype(np.float16)


def descritores(itens, modelo, lado=320, lote=64, mostrar_a_cada=4000):
    """Descritor SSCD de cada item (caminho de arquivo ou imagem PIL). Devolve N × 512 (float16, norma 1)."""
    if modelo is None:
        return _descritor_simples(itens)
    import torch
    from torch.utils.data import Dataset, DataLoader
    from torchvision import transforms as T
    tf = T.Compose([T.Resize([lado, lado]), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    class _DS(Dataset):
        def __len__(self): return len(itens)
        def __getitem__(self, k):
            it = itens[k]
            return tf((it if isinstance(it, Image.Image) else Image.open(it)).convert("RGB"))

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    modelo = modelo.to(dev)
    saida, feitos, t0 = [], 0, time.time()
    workers = 2 if (len(itens) and not isinstance(itens[0], Image.Image)) else 0
    with torch.no_grad():
        for X in DataLoader(_DS(), batch_size=lote, num_workers=workers):
            with torch.autocast(dev, enabled=dev == "cuda"):
                e = modelo(X.to(dev))
            saida.append(torch.nn.functional.normalize(e.float(), dim=1).cpu().numpy().astype(np.float16))
            feitos += len(X)
            if mostrar_a_cada and feitos // mostrar_a_cada != (feitos - len(X)) // mostrar_a_cada:
                print(f"  {feitos}/{len(itens)} imagens ({time.time() - t0:.0f} s)", flush=True)
    return np.concatenate(saida)


def vizinhos(E, k=20, minimo=0.4, bloco=2048):
    """Para cada imagem, as k mais parecidas (cosseno = produto interno dos descritores).
    Devolve os pares únicos (i < j) com semelhança ≥ minimo: DataFrame i, j, cos."""
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    En = torch.tensor(E, dtype=torch.float32, device=dev)
    k = min(k, len(E) - 1)
    ii, jj, ss = [], [], []
    for ini in range(0, len(E), bloco):
        S = En[ini:ini + bloco] @ En.T
        S[torch.arange(S.shape[0]), torch.arange(ini, ini + S.shape[0])] = -1      # a própria imagem não conta
        val, idx = S.topk(k, dim=1)
        ok = val >= minimo
        lin = torch.arange(ini, ini + S.shape[0], device=dev)[:, None].expand_as(idx)
        ii.append(lin[ok].cpu().numpy()); jj.append(idx[ok].cpu().numpy()); ss.append(val[ok].cpu().numpy())
    i, j, s = np.concatenate(ii), np.concatenate(jj), np.concatenate(ss)
    df = pd.DataFrame({"i": np.minimum(i, j), "j": np.maximum(i, j), "cos": s.round(4)})
    return df.sort_values("cos", ascending=False).drop_duplicates(["i", "j"]).reset_index(drop=True)


# ---------------------------------------------------------------------
# Verificação geométrica (tentativa 3): duas imagens são CÓPIA se uma pode ser
# levada em cima da outra por giro + zoom + deslocamento (+ espelho) e, depois de
# alinhadas, os pixels coincidem (correlação alta). Pontos-chave ORB + RANSAC.
# ---------------------------------------------------------------------
LADO_VERIF = 256


def miniatura_cinza(fonte, lado=LADO_VERIF):
    """Imagem (caminho, PIL ou array) → uint8 lado×lado, com contraste esticado entre os percentis 0,5 e 99,5."""
    if isinstance(fonte, np.ndarray):
        a = fonte.astype(np.float32)
    else:
        im = fonte if isinstance(fonte, Image.Image) else Image.open(fonte)
        a = np.asarray(im, dtype=np.float32)
        if a.ndim == 3: a = a[..., :3].mean(-1)
    lo, hi = np.percentile(a, [0.5, 99.5])
    a = np.clip((a - lo) / (hi - lo + 1e-6), 0, 1) * 255
    return np.asarray(Image.fromarray(a.astype(np.uint8)).resize((lado, lado), Image.BILINEAR))


class Verificador:
    """Guarda os pontos-chave de cada miniatura (normal e espelhada) para não recalcular."""
    def __init__(self, miniaturas):
        import cv2
        self.cv2, self.mini, self.cache = cv2, miniaturas, {}
        self.orb = cv2.ORB_create(nfeatures=600, fastThreshold=8)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    def _feat(self, chave, img, espelho):
        k = (chave, espelho)
        if k not in self.cache:
            g = self.cv2.medianBlur(np.ascontiguousarray(img[:, ::-1] if espelho else img), 3)   # tira o ruído "sal e pimenta"
            kp, des = self.orb.detectAndCompute(g, None)
            self.cache[k] = (np.float32([p.pt for p in kp]), des, g)
        return self.cache[k]

    def comparar(self, a, b, img_a=None, img_b=None):
        """Leva b (normal ou espelhada) para cima de a. Devolve dict com pontos coerentes (inliers),
        correlação depois de alinhar, a transformação M (b → a) e se b foi espelhada."""
        cv2 = self.cv2
        ia = self.mini[a] if img_a is None else img_a
        ib = self.mini[b] if img_b is None else img_b
        pa_, da, ga = self._feat(a, ia, False)
        melhor = {"inliers": 0, "corr": -1.0, "M": None, "espelho": False}
        if da is None or len(pa_) < 8: return melhor
        for esp in (False, True):
            pb_, db, gb = self._feat(b, ib, esp)
            if db is None or len(pb_) < 8: continue
            m = self.bf.match(da, db)
            if len(m) < 8: continue
            src = pb_[[x.trainIdx for x in m]]; dst = pa_[[x.queryIdx for x in m]]
            M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0, maxIters=2000, confidence=0.99)
            if M is None: continue
            escala = float(np.sqrt(abs(np.linalg.det(M[:, :2]))))
            if not 0.6 <= escala <= 1.7: continue
            n = LADO_VERIF
            alinhada = cv2.warpAffine(gb, M, (n, n), flags=cv2.INTER_LINEAR, borderValue=0)
            valido = cv2.warpAffine(np.ones_like(gb), M, (n, n), flags=cv2.INTER_NEAREST, borderValue=0) > 0
            if valido.mean() < 0.5: continue
            x, y = ga[valido].astype(np.float32), alinhada[valido].astype(np.float32)
            corr = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else -1.0
            if (corr, int(inl.sum())) > (melhor["corr"], melhor["inliers"]):
                melhor = {"inliers": int(inl.sum()), "corr": corr, "M": M, "espelho": esp}
        return melhor


def caixa_pela_transformacao(caixa_norm, M, espelho, lado=LADO_VERIF):
    """Caixa normalizada da imagem b → caixa normalizada na imagem a, usando a transformação da verificação."""
    x1, y1, x2, y2 = [v * lado for v in caixa_norm]
    if espelho:
        x1, x2 = lado - 1 - x2, lado - 1 - x1
    cantos = np.array([[x1, y1, 1], [x2, y1, 1], [x1, y2, 1], [x2, y2, 1]]) @ np.asarray(M).T
    c = [cantos[:, 0].min(), cantos[:, 1].min(), cantos[:, 0].max(), cantos[:, 1].max()]
    return [float(np.clip(v / lado, 0, 1)) for v in c]


# ---------------------------------------------------------------------
# Base do Figshare (Cheng et al., 2015) — só como fonte de caixas de especialistas e
# do ID do paciente. Cópia pública no Hugging Face (chehablab/JCBTD, CC BY 4.0, ~290 MB).
# ---------------------------------------------------------------------
FIGSHARE_HF = "chehablab/JCBTD"
ROTULO_FIGSHARE = {1: "meningioma", 2: "glioma", 3: "hipofise"}


def _abrir_bytes(v):
    if isinstance(v, dict): v = v.get("bytes")
    return Image.open(io.BytesIO(v))


def carregar_figshare(pasta, modo_teste=False, pasta_kaggle_teste=None):
    """Devolve (DataFrame com fig_id, pid, classe, caixa normalizada x1..y2, e a lista de miniaturas 256×256)."""
    if modo_teste:
        return _figshare_sintetico(pasta_kaggle_teste)
    from huggingface_hub import snapshot_download
    local = snapshot_download(repo_id=FIGSHARE_HF, repo_type="dataset", allow_patterns=["*.parquet"], local_dir=os.path.join(pasta, "jcbtd"))
    arqs = sorted(glob.glob(os.path.join(local, "**", "*.parquet"), recursive=True))
    df = pd.concat([pd.read_parquet(a) for a in arqs], ignore_index=True)
    col = {c.lower(): c for c in df.columns}
    c_pid = col.get("patient_id") or col.get("pid"); c_lab = col.get("label") or col.get("label_id")
    c_id = col.get("slice_id") or col.get("id")
    linhas, minis = [], []
    for r in df.itertuples(index=False):
        r = r._asdict()
        img = np.asarray(_abrir_bytes(r[col["image"]]), dtype=np.float32)
        if img.ndim == 3: img = img[..., :3].mean(-1)
        m = np.asarray(_abrir_bytes(r[col["mask"]])) > 0
        if m.ndim == 3: m = m[..., 0]
        ys, xs = np.nonzero(m)
        if not len(xs): continue
        h, w = m.shape
        linhas.append({"fig_id": str(r[c_id]), "pid": str(r[c_pid]), "classe": ROTULO_FIGSHARE.get(int(r[c_lab])),
                       "x1": xs.min() / w, "y1": ys.min() / h, "x2": (xs.max() + 1) / w, "y2": (ys.max() + 1) / h})
        minis.append(miniatura_cinza(img))
    return pd.DataFrame(linhas), minis


def _figshare_sintetico(pasta_kaggle):
    """Modo teste: as imagens originais 512×512 de tumor da base sintética fazem o papel do Figshare."""
    v = pd.read_csv(os.path.join(pasta_kaggle, "_figshare.csv"))
    minis = [miniatura_cinza(os.path.join(pasta_kaggle, a)) for a in v.arquivo_fig]
    return v.drop(columns=["arquivo_fig"]).reset_index(drop=True), minis


def aumentar_como_a_base(im, rng):
    """Imita as alterações que vemos nas cópias da base (espelho, giro pequeno, zoom,
    ruído 'sal e pimenta', brilho). Aplica de 2 a 4 delas, sorteadas. Usado só para calibrar o limiar."""
    from PIL import ImageEnhance
    im = im.convert("L")
    ops = rng.permutation(["espelho", "giro", "zoom", "ruido", "brilho"])[: int(rng.integers(2, 5))]
    for op in ops:
        if op == "espelho":
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
        elif op == "giro":
            im = im.rotate(float(rng.uniform(-15, 15)), resample=Image.BILINEAR)
        elif op == "zoom":
            w, h = im.size; f = float(rng.uniform(0.78, 0.92))
            x0, y0 = int(rng.uniform(0, 1 - f) * w), int(rng.uniform(0, 1 - f) * h)
            im = im.crop((x0, y0, x0 + int(f * w), y0 + int(f * h))).resize((w, h), Image.BILINEAR)
        elif op == "ruido":
            a = np.asarray(im).copy(); m = rng.random(a.shape)
            a[m < 0.015] = 0; a[m > 0.985] = 255; im = Image.fromarray(a)
        elif op == "brilho":
            im = ImageEnhance.Brightness(im).enhance(float(rng.uniform(0.75, 1.25)))
    return im.convert("RGB")


# =====================================================================
# 5. Divisão sem vazamento
# =====================================================================
def dividir_por_grupo(df, col_grupo, col_estrato, fracoes=(0.70, 0.15, 0.15), seed=SEED, n_dobras=20):
    """Treino/val/teste com cada grupo inteiro numa parte só e proporção de classes parecida.
    StratifiedGroupKFold em 20 dobras: 14 → treino, 3 → validação, 3 → teste (70/15/15)."""
    from sklearn.model_selection import StratifiedGroupKFold
    n_dobras = min(n_dobras, df[col_grupo].nunique())
    sgkf = StratifiedGroupKFold(n_splits=n_dobras, shuffle=True, random_state=seed)
    dobra = np.zeros(len(df), dtype=int)
    for f, (_, idx) in enumerate(sgkf.split(df, df[col_estrato], groups=df[col_grupo])):
        dobra[idx] = f
    n_tr = round(fracoes[0] * n_dobras); n_va = max(1, round(fracoes[1] * n_dobras))
    return np.where(dobra < n_tr, "treino", np.where(dobra < n_tr + n_va, "val", "teste"))


def dividir_por_imagem(df, col_estrato, fracoes=(0.70, 0.15, 0.15), seed=SEED):
    """A divisão 'ingênua', sorteando imagens (como no artigo), só para comparação."""
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(df))
    tr, resto = train_test_split(idx, train_size=fracoes[0], stratify=df[col_estrato], random_state=seed)
    va, te = train_test_split(resto, train_size=fracoes[1] / (fracoes[1] + fracoes[2]),
                              stratify=df[col_estrato].iloc[resto], random_state=seed)
    part = np.empty(len(df), dtype=object)
    part[tr], part[va], part[te] = "treino", "val", "teste"
    return part


# =====================================================================
# 6. Caixas e formato YOLO
# =====================================================================
# Formato YOLO: um .txt por imagem, uma linha por caixa:  classe cx cy w h  (tudo de 0 a 1).
def px_para_yolo(caixa, w, h):
    x1, y1, x2, y2 = caixa
    return ((x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h)


def yolo_para_px(cx, cy, bw, bh, w, h):
    return [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]


def ler_zip_rotulos(caminho_zip):
    """Lê o zip exportado pelo makesense.ai (ou CVAT/Roboflow) no formato YOLO.
    Devolve {nome_da_imagem_sem_extensao: [(classe, cx, cy, w, h), ...]}."""
    rot = {}
    with zipfile.ZipFile(caminho_zip) as zf:
        for nome in zf.namelist():
            base = os.path.basename(nome)
            if not base.lower().endswith(".txt") or base.lower() in ("classes.txt", "labels.txt", "readme.txt"):
                continue
            linhas = zf.read(nome).decode("utf-8", errors="ignore").strip().splitlines()
            caixas = []
            for l in linhas:
                v = l.split()
                if len(v) >= 5:
                    caixas.append((int(float(v[0])), *map(float, v[1:5])))
            rot[os.path.splitext(base)[0]] = caixas
    return rot


def escrever_rotulo_yolo(caminho_txt, caixas_px, w, h, classe=0):
    with open(caminho_txt, "w") as f:
        for c in caixas_px:
            cx, cy, bw, bh = px_para_yolo(c, w, h)
            f.write(f"{classe} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")


def montar_dataset_yolo(destino, itens, nome_classe="tumor"):
    """Monta a pasta que o YOLO lê: images/{treino,val} + labels/{treino,val} + data.yaml.
    itens: lista de dicts com particao ('treino'/'val'), id, caminho, w, h, caixas (lista em pixels;
    lista vazia = imagem sem tumor, usada como 'fundo')."""
    if os.path.exists(destino):
        shutil.rmtree(destino)
    for parte in ("treino", "val"):
        os.makedirs(os.path.join(destino, "images", parte), exist_ok=True)
        os.makedirs(os.path.join(destino, "labels", parte), exist_ok=True)
    for it in itens:
        ext = os.path.splitext(it["caminho"])[1].lower()
        shutil.copy(it["caminho"], os.path.join(destino, "images", it["particao"], it["id"] + ext))
        escrever_rotulo_yolo(os.path.join(destino, "labels", it["particao"], it["id"] + ".txt"),
                             it["caixas"], it["w"], it["h"])
    yaml = os.path.join(destino, "data.yaml")
    with open(yaml, "w") as f:
        f.write(f"path: {os.path.abspath(destino)}\ntrain: images/treino\nval: images/val\nnames:\n  0: {nome_classe}\n")
    return yaml


def desenhar(ax, caminho, caixas=(), cores=("lime",), titulo=None, rotulos=None):
    """Mostra a imagem com caixas [x1, y1, x2, y2] em pixels."""
    import matplotlib.pyplot as plt
    ax.imshow(abrir_rgb(caminho)); ax.axis("off")
    for n, c in enumerate(caixas):
        if c is None or (isinstance(c, float) and np.isnan(c)): continue
        cor = cores[n % len(cores)]
        ax.add_patch(plt.Rectangle((c[0], c[1]), c[2] - c[0], c[3] - c[1], fill=False, ec=cor, lw=1.8))
        if rotulos:
            ax.text(c[0], c[1] - 3, rotulos[n], color=cor, fontsize=7, backgroundcolor="black")
    if titulo: ax.set_title(titulo, fontsize=8)


# =====================================================================
# 7. Métricas
# =====================================================================
def iou(a, b):
    """IoU entre duas caixas [x1, y1, x2, y2]."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = lambda c: max(0.0, c[2] - c[0]) * max(0.0, c[3] - c[1])
    uniao = area(a) + area(b) - inter
    return inter / uniao if uniao > 0 else 0.0


def melhor_iou(caixa, verdades):
    """Maior IoU entre uma caixa prevista e qualquer caixa verdadeira da imagem."""
    return max((iou(caixa, v) for v in verdades), default=0.0)


def metricas_por_classe(y_true, y_pred, classes):
    """Sensibilidade, especificidade, precisão e F1 de cada classe + matriz de confusão."""
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    linhas = []
    for i, c in enumerate(classes):
        vp = cm[i, i]; fn = cm[i].sum() - vp; fp = cm[:, i].sum() - vp; vn = cm.sum() - vp - fn - fp
        sens = vp / (vp + fn) if vp + fn else np.nan
        esp = vn / (vn + fp) if vn + fp else np.nan
        prec = vp / (vp + fp) if vp + fp else np.nan
        f1 = 2 * prec * sens / (prec + sens) if (prec + sens) else np.nan
        linhas.append({"classe": c, "suporte": int(cm[i].sum()), "sensibilidade": sens,
                       "especificidade": esp, "precisao": prec, "f1": f1})
    return pd.DataFrame(linhas).round(4), cm


def curva_limiar(confs, ious, limiares=None, iou_min=0.5):
    """Para cada limiar de confiança da MELHOR caixa de cada imagem com tumor:
    cobertura = fração das imagens cuja caixa passou do limiar (aceitas);
    precisao  = fração das aceitas com IoU ≥ iou_min com a caixa humana;
    iou_medio = IoU médio das aceitas."""
    confs, ious = np.asarray(confs, float), np.asarray(ious, float)
    if limiares is None: limiares = np.round(np.arange(0.05, 0.96, 0.05), 2)
    linhas = []
    for t in limiares:
        ok = confs >= t
        linhas.append({"limiar": float(t), "cobertura": float(ok.mean()) if len(ok) else 0.0,
                       "precisao": float((ious[ok] >= iou_min).mean()) if ok.any() else np.nan,
                       "iou_medio_aceitas": float(ious[ok].mean()) if ok.any() else np.nan})
    return pd.DataFrame(linhas)


# =====================================================================
# 8. Base sintética (só para testar os notebooks sem baixar a base real)
# =====================================================================
def gerar_kaggle_sintetico(pasta=None, seed=1):
    """Base com a 'cara' da base do Kaggle: 4 pastas de classe, cópias giradas/espelhadas,
    tamanhos diferentes e uma imagem repetida em duas classes. Guarda a caixa verdadeira
    de cada imagem em _verdade.csv (só o modo teste usa, para simular a anotação humana)."""
    pasta = pasta or "/tmp/kaggle_sintetico"
    marca = os.path.join(pasta, ".pronto")
    if os.path.exists(marca): return pasta
    rng = np.random.default_rng(seed)
    nomes = {"glioma": "glioma_tumor", "meningioma": "meningioma_tumor", "hipofise": "pituitary_tumor", "normal": "Normal"}
    for v in nomes.values(): os.makedirs(os.path.join(pasta, "Data", v), exist_ok=True)
    verdade, figs, n = [], [], 0

    def cerebro(lado, brilho):
        yy, xx = np.ogrid[:lado, :lado]
        oy, ox = rng.uniform(0.42, 0.58, 2) * lado
        ay, ax = rng.uniform(0.30, 0.46) * lado, rng.uniform(0.26, 0.40) * lado
        cer = ((yy - oy) ** 2 / ay ** 2 + (xx - ox) ** 2 / ax ** 2) <= 1
        im = np.where(cer, rng.normal(brilho, 18, (lado, lado)), rng.normal(8, 3, (lado, lado)))
        for _ in range(int(rng.integers(4, 9))):                             # estruturas internas (cada corte é diferente)
            sy, sx = rng.uniform(0.2, 0.8, 2) * lado
            r = rng.uniform(0.04, 0.12) * lado
            im[((yy - sy) ** 2 + (xx - sx) ** 2) <= r ** 2] += rng.choice([-60, -40, 35])
        return im, yy, xx

    def salvar(im, classe, caixa, lado):
        nonlocal n
        nome = os.path.join(pasta, "Data", nomes[classe], f"img{n:05d}.jpg")
        Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).save(nome, quality=92)
        verdade.append({"arquivo": os.path.relpath(nome, pasta), "x1": caixa[0] if caixa else None,
                        "y1": caixa[1] if caixa else None, "x2": caixa[2] if caixa else None,
                        "y2": caixa[3] if caixa else None})
        n += 1
        return nome

    por_classe = {"glioma": 70, "meningioma": 70, "hipofise": 25}
    for classe, qtd in por_classe.items():
        for _ in range(qtd):
            lado = int(rng.choice([256, 512]))
            im, yy, xx = cerebro(lado, 95)
            cy, cx = rng.integers(int(lado * 0.3), int(lado * 0.7), 2)
            ry, rx = rng.integers(lado // 22, lado // 8, 2)
            tumor = ((yy - cy) ** 2 / ry ** 2 + (xx - cx) ** 2 / rx ** 2) <= 1
            im[tumor] += 110 if classe == "meningioma" else 80
            caixa = [float(cx - rx), float(cy - ry), float(cx + rx + 1), float(cy + ry + 1)]
            orig = salvar(im, classe, caixa, lado)
            if lado == 512 and rng.random() < 0.7:                           # "veio do Figshare"
                os.makedirs(os.path.join(pasta, ".figshare"), exist_ok=True)
                arq_fig = os.path.join(".figshare", f"f{len(figs):04d}.png")
                Image.fromarray((255 * (np.clip(im, 0, 255) / 255) ** 0.8).astype(np.uint8)).save(os.path.join(pasta, arq_fig))
                figs.append({"fig_id": str(len(figs) + 1), "pid": f"p{len(figs) // 3:03d}", "classe": classe,
                             "x1": caixa[0] / lado, "y1": caixa[1] / lado, "x2": caixa[2] / lado, "y2": caixa[3] / lado,
                             "arquivo_fig": arq_fig})
                cop = aumentar_como_a_base(Image.open(orig), rng).convert("L").resize((224, 224), Image.BILINEAR)
                salvar(np.asarray(cop, np.float32), classe, None, 224)        # cópia aumentada em 224×224 (caixa desconhecida)
            if rng.random() < 0.3:                                           # cópia aumentada (D4)
                k = int(rng.integers(1, 8))
                norm = [caixa[0] / lado, caixa[1] / lado, caixa[2] / lado, caixa[3] / lado]
                c2 = [v * lado for v in d4_caixa(norm, k)]
                salvar(np.ascontiguousarray(d4(im, k)), classe, c2, lado)
    for _ in range(60):                                                      # normais: "outro aparelho"
        im, _, _ = cerebro(224, 130)
        salvar(im, "normal", None, 224)
    # uma imagem repetida em duas pastas (conflito de rótulo, acontece em bases montadas)
    prim = os.path.join(pasta, verdade[0]["arquivo"])
    dest = os.path.join(pasta, "Data", nomes["meningioma"], f"img{n:05d}.jpg")
    shutil.copy(prim, dest)
    verdade.append({**verdade[0], "arquivo": os.path.relpath(dest, pasta)}); n += 1
    pd.DataFrame(verdade).to_csv(os.path.join(pasta, "_verdade.csv"), index=False)
    pd.DataFrame(figs).to_csv(os.path.join(pasta, "_figshare.csv"), index=False)
    open(marca, "w").close()
    return pasta


def verdade_sintetica(pasta):
    """Caixas verdadeiras da base sintética: {caminho_relativo: [x1, y1, x2, y2] ou None}."""
    v = pd.read_csv(os.path.join(pasta, "_verdade.csv"))
    return {r.arquivo: (None if pd.isna(r.x1) else [r.x1, r.y1, r.x2, r.y2]) for r in v.itertuples()}
