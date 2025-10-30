import os
import sys
import csv
import json
import hashlib
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from datetime import datetime

# === Config por defecto ===
WHITELIST_EXT = {
    ".py",
    ".pyi",
    ".txt",
    ".md",
    ".json",
    ".yaml",
    ".yml",
    ".ini",
    ".cfg",
    ".toml",
    ".csv",
}
EXCLUDE_DIRS = {
    "__pycache__",
    ".git",
    ".github",
    ".venv",
    ".mypy_cache",
    ".pytest_cache",
    ".idea",
    ".vscode",
    "dist",
    "build",
}
# Tamaño máximo por ZIP (bytes). 45 MB por defecto para asegurar lectura completa aquí.
MAX_ZIP_BYTES = 45 * 1024 * 1024


def sha256_of_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def count_lines(p: Path) -> int:
    try:
        with p.open("r", encoding="utf-8", errors="ignore") as f:
            return sum(1 for _ in f)
    except Exception:
        return 0


def gather_files(root: Path):
    files = []
    for dirpath, dirnames, filenames in os.walk(root):
        # filtra dirs excluidos
        dirnames[:] = [d for d in dirnames if d not in EXCLUDE_DIRS]
        for name in filenames:
            ext = Path(name).suffix.lower()
            if ext in WHITELIST_EXT:
                full = Path(dirpath) / name
                files.append(full)
    files.sort()
    return files


def write_indexes(
    root: Path,
    rel_paths,
    abs_paths,
    sizes,
    hashes,
    lines,
    manifest_meta: dict,
    target_dir: Path,
):
    # FILE_TREE.txt
    tree_txt = target_dir / "FILE_TREE.txt"
    # Creamos un árbol textual simple por carpetas
    tree_lines = []
    last_parts = []
    for rp in rel_paths:
        parts = Path(rp).parts
        # imprime diferencias de nivel
        for i, part in enumerate(parts[:-1]):
            if i >= len(last_parts) or last_parts[i] != part:
                # nueva rama
                indent = "   " * i
                tree_lines.append(f"{indent}{part}/")
        last_parts = list(parts[:-1])
        indent = "   " * (len(parts) - 1)
        tree_lines.append(f"{indent}{parts[-1]}")
    tree_txt.write_text("\n".join(tree_lines), encoding="utf-8")

    # FILE_LIST.csv
    csv_path = target_dir / "FILE_LIST.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["relpath", "size_bytes", "sha256", "line_count"])
        for rp, s, h, ln in zip(rel_paths, sizes, hashes, lines):
            w.writerow([rp, s, h, ln])

    # MANIFEST.json
    manifest = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "root": str(root),
        "total_files": len(rel_paths),
        "total_size_bytes": int(sum(sizes)),
        "extensions_included": sorted({Path(p).suffix.lower() for p in rel_paths}),
        "exclude_dirs": sorted(list(EXCLUDE_DIRS)),
        "whitelist_ext": sorted(list(WHITELIST_EXT)),
        "meta": manifest_meta,
        "files": [
            {
                "relpath": rp,
                "size": int(s),
                "sha256": h,
                "lines": int(ln),
            }
            for rp, s, h, ln in zip(rel_paths, sizes, hashes, lines)
        ],
    }
    (target_dir / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    # README_UPLOAD.txt
    (target_dir / "README_UPLOAD.txt").write_text(
        (
            "Este paquete fue preparado para ChatGPT (lectura completa sin binarios).\n"
            "- Solo extensiones de texto incluidas.\n"
            "- Indices: FILE_TREE.txt, FILE_LIST.csv, MANIFEST.json.\n"
            "- Si hay varias partes, súbelas todas (part1, part2, ...).\n"
        ),
        encoding="utf-8",
    )


def approx_zip_size(rel_paths, abs_paths):
    # Estimación grosera: sum tamaños + 2% overhead. No es exacto pero guía el particionado.
    total = sum(p.stat().st_size for p in abs_paths)
    return int(total * 1.02)


def bucketize_by_size(rel_paths, abs_paths, max_bytes):
    buckets = []
    cur_rel, cur_abs = [], []
    cur_bytes = 0
    for rp, ap in zip(rel_paths, abs_paths):
        sz = ap.stat().st_size
        if cur_rel and (cur_bytes + sz) > max_bytes:
            buckets.append((cur_rel, cur_abs))
            cur_rel, cur_abs = [], []
            cur_bytes = 0
        cur_rel.append(rp)
        cur_abs.append(ap)
        cur_bytes += sz
    if cur_rel:
        buckets.append((cur_rel, cur_abs))
    return buckets


def build_zip_parts(
    project_root: Path,
    source_dir: Path,
    dest_base: Path,
    max_zip_bytes: int = MAX_ZIP_BYTES,
):
    all_files = gather_files(source_dir)
    if not all_files:
        print(
            "No se encontraron archivos de texto para incluir. Revisa la lista blanca de extensiones."
        )
        sys.exit(2)

    # rutas relativas respecto al directorio que contiene la carpeta raíz del proyecto
    parent = source_dir.parent
    rel_paths = [str(p.relative_to(parent)).replace("\\", "/") for p in all_files]

    # Si cabe en un solo ZIP, no partimos
    est_bytes = approx_zip_size(rel_paths, all_files)
    if est_bytes <= max_zip_bytes:
        parts = [(rel_paths, all_files)]
    else:
        parts = bucketize_by_size(rel_paths, all_files, max_zip_bytes)

    created = []
    for idx, (rps, aps) in enumerate(parts, start=1):
        # carpeta temporal lógica para índices (no toca el disco fuera del zip)
        tmp_dir = Path(f"__zipindex_part{idx}")
        tmp_dir.mkdir(exist_ok=True)
        try:
            sizes = [p.stat().st_size for p in aps]
            hashes = [sha256_of_file(p) for p in aps]
            lines = [count_lines(p) for p in aps]
            meta = {"part_index": idx, "parts_total": len(parts)}
            write_indexes(source_dir, rps, aps, sizes, hashes, lines, meta, tmp_dir)

            zname = (
                f"{dest_base}_part{idx}.zip" if len(parts) > 1 else f"{dest_base}.zip"
            )
            zpath = project_root / zname
            with ZipFile(zpath, "w", ZIP_DEFLATED) as z:
                # Añade índices al root del ZIP
                for aux in [
                    "FILE_TREE.txt",
                    "FILE_LIST.csv",
                    "MANIFEST.json",
                    "README_UPLOAD.txt",
                ]:
                    z.write(tmp_dir / aux, arcname=aux)
                # Añade archivos del proyecto
                for rp, ap in zip(rps, aps):
                    z.write(ap, arcname=rp)

            # Validación básica: listar y comparar
            with ZipFile(zpath, "r") as z:
                names = set(z.namelist())
            expected = {
                "FILE_TREE.txt",
                "FILE_LIST.csv",
                "MANIFEST.json",
                "README_UPLOAD.txt",
            } | set(rps)
            missing = expected - names
            if missing:
                print(
                    f"[ADVERTENCIA] Al validar {zname}, faltan entradas: {sorted(list(missing))[:5]} ..."
                )
            else:
                print(f"[OK] Validado {zname} ({len(names)} entradas).")

            created.append(zpath)
        finally:
            # limpiar índices temporales
            for f in tmp_dir.glob("*"):
                try:
                    f.unlink()
                except OSError:
                    pass
            try:
                tmp_dir.rmdir()
            except OSError:
                pass
    return created


def main():
    # Uso:
    #   python make_readable_zip.py [ruta_fuente] [dest_base] [max_mb]
    # Ejemplo recomendado desde C:\...\sf3_agent_B:
    #   python make_readable_zip.py sf3_agent sf3_agent_readable 45
    argv = sys.argv[1:]

    source = Path(argv[0]) if len(argv) >= 1 else Path("sf3_agent")
    dest_base = argv[1] if len(argv) >= 2 else "sf3_agent_readable"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest_base_with_ts = f"{dest_base}_{timestamp}"
    max_mb = int(argv[2]) if len(argv) >= 3 else 45

    source = source.resolve()
    project_root = source.parent  # lugar donde quedarán los .zip
    created = build_zip_parts(
        project_root=project_root,
        source_dir=source,
        dest_base=dest_base_with_ts,
        max_zip_bytes=max_mb * 1024 * 1024,
    )

    print("\n=== Resumen ===")
    print(f"Prefijo de archivos: {dest_base_with_ts}")
    for p in created:
        print(f"Creado: {p}  ({p.stat().st_size/1024/1024:.2f} MB)")
    print("Sube aquí TODAS las partes generadas (en orden). ")


if __name__ == "__main__":
    main()
