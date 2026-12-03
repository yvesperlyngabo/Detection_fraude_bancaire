"""Import CSV robuste : validation, idempotence, déduplication et reporting.

Le fichier est lu par blocs pour ne pas saturer la mémoire. Chaque ligne reçoit une
empreinte métier (`source_hash`) unique : un même fichier réimporté ne crée aucun
doublon, et une ligne déjà présente est ignorée. Les lignes invalides sont rejetées
avec un motif, sans être persistées.
"""
from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass, field

import pandas as pd

from core import db, ml, services
from model import sources

PREVIEW_KEYS = {
    "card_banking": ["Time", "Amount"],
    "mobile_money": ["step", "type", "amount"],
    "ecommerce": ["trans_date_trans_time", "category", "merchant", "amt", "city_pop"],
}
ID_COLUMNS = ("external_id", "transaction_id", "trans_num", "id")
MAX_ERROR_DETAILS = 500
MAX_REJECTED_PREVIEW = 1000


@dataclass
class ImportReport:
    batch_id: str
    filename: str
    channel: str
    total: int = 0
    inserted: int = 0
    duplicates: int = 0
    rejected: int = 0
    status: str = "COMPLETED"
    missing: list[str] = field(default_factory=list)
    errors: list[dict] = field(default_factory=list)
    rejected_rows: list[dict] = field(default_factory=list)
    by_decision: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "batch_id": self.batch_id,
            "filename": self.filename,
            "channel": self.channel,
            "total": self.total,
            "inserted": self.inserted,
            "duplicates": self.duplicates,
            "rejected": self.rejected,
            "status": self.status,
            "missing": list(self.missing),
            "errors": list(self.errors),
            "rejected_rows": list(self.rejected_rows),
            "by_decision": dict(self.by_decision),
        }


def _normalise(value):
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, AttributeError):
            pass
    return value


def _canonical_hash(channel: str, row: dict, required: list[str]) -> str:
    external = None
    for col in ID_COLUMNS:
        if col in row and row.get(col) not in (None, ""):
            external = str(row.get(col))
            break
    if external:
        payload = {"channel": channel, "external_id": external}
    else:
        payload = {
            "channel": channel,
            "row": {col: _normalise(row.get(col)) for col in sorted(required)},
        }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _preview(row: dict, channel: str) -> dict:
    data = {}
    for key in PREVIEW_KEYS[channel]:
        value = _normalise(row.get(key))
        data[key] = value
    return data


def preview_csv(file_obj, channel: str, nrows: int = 50) -> tuple[pd.DataFrame, dict]:
    """Retourne un aperçu et les anomalies de structure détectées."""
    if hasattr(file_obj, "seek"):
        file_obj.seek(0)
    try:
        raw = pd.read_csv(file_obj, nrows=nrows)
    except Exception as exc:
        return pd.DataFrame(), {"error": f"Lecture impossible : {type(exc).__name__}", "missing": []}
    required = ml.CHANNELS[channel]["required"]
    missing = [c for c in required if c not in raw.columns]
    anomalies = []
    if missing:
        anomalies.append(f"{len(missing)} colonne(s) manquante(s) : {', '.join(missing[:6])}")
    amount_col = ml.CHANNELS[channel]["amount_col"]
    if amount_col in raw.columns and not raw.empty:
        amounts = pd.to_numeric(raw[amount_col], errors="coerce")
        if amounts.isna().any():
            anomalies.append(f"{int(amounts.isna().sum())} montant(s) non numérique(s)")
        if (amounts < 0).any():
            anomalies.append(f"{int((amounts < 0).sum())} montant(s) négatif(s)")
    return raw, {
        "missing": missing,
        "anomalies": anomalies,
        "columns": list(raw.columns),
        "required": required,
        "amount_col": amount_col,
    }


def _is_valid_row(row: dict, required: list[str], amount_col: str) -> tuple[bool, str]:
    for col in required:
        value = _normalise(row.get(col))
        if value is None or (isinstance(value, str) and not value.strip()):
            return False, f"Valeur manquante : {col}"
    try:
        amount = float(row.get(amount_col))
    except (TypeError, ValueError):
        return False, f"Montant non numérique : {amount_col}"
    if amount < 0:
        return False, "Montant négatif"
    if amount != amount or amount in (float("inf"), float("-inf")):
        return False, "Montant non fini"
    return True, ""


def _existing_hashes(hashes: list[str]) -> set[str]:
    found: set[str] = set()
    for start in range(0, len(hashes), 400):
        chunk = hashes[start:start + 400]
        if not chunk:
            continue
        placeholders = ",".join("?" * len(chunk))
        rows = db.query_all(
            f"SELECT source_hash FROM transactions WHERE source_hash IN ({placeholders})",
            tuple(chunk),
        )
        found.update(r["source_hash"] for r in rows if r.get("source_hash"))
    return found


def _score_chunk(channel: str, rows: list[dict], etat: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frame = pd.DataFrame(rows).reset_index(drop=True)
    features = sources.preparer_lignes(channel, frame, etat)
    scored = ml.score_prepared(channel, features).reset_index(drop=True)
    return frame, features, scored


def run_import(file_obj, channel: str, actor: str, role: str, filename: str,
               chunk_size: int = 1000) -> ImportReport:
    if channel not in ml.CHANNELS:
        raise ValueError("Canal inconnu.")
    report = ImportReport(batch_id=db.new_id("IMP-"), filename=filename or "upload.csv", channel=channel)
    db.execute(
        "INSERT INTO import_batches(id, filename, channel, actor, total_rows, inserted, duplicates, "
        "rejected, status, created_at) VALUES(?,?,?,?,0,0,0,0,'RUNNING',?)",
        (report.batch_id, report.filename, channel, actor, db.now()),
    )

    model = services.get_active_model(channel)
    if not model:
        report.status = "FAILED"
        report.errors.append({"line": 0, "reason": "Aucun modèle actif pour ce canal."})
        _finish_batch(report)
        return report

    required = ml.CHANNELS[channel]["required"]
    amount_col = ml.CHANNELS[channel]["amount_col"]
    etat = ml.load_artifact(channel).get("etat")
    seen: set[str] = set()

    if hasattr(file_obj, "seek"):
        file_obj.seek(0)
    try:
        reader = pd.read_csv(file_obj, chunksize=chunk_size, low_memory=False)
    except Exception as exc:
        report.status = "FAILED"
        report.errors.append({"line": 0, "reason": f"Lecture impossible : {type(exc).__name__}"})
        _finish_batch(report)
        return report

    for chunk in reader:
        chunk.columns = [str(c).strip() for c in chunk.columns]
        missing = [c for c in required if c not in chunk.columns]
        if missing:
            report.status = "FAILED"
            report.missing = missing
            report.total += len(chunk)
            report.rejected += len(chunk)
            report.errors.append({
                "line": 1,
                "reason": "Colonnes manquantes : " + ", ".join(missing[:8]),
            })
            break

        valid_rows: list[dict] = []
        valid_lines: list[int] = []
        valid_hashes: list[str] = []
        for idx, row in chunk.iterrows():
            line = int(idx) + 2
            record = row.to_dict()
            ok, reason = _is_valid_row(record, required, amount_col)
            if not ok:
                report.rejected += 1
                _add_error(report, line, reason, record)
                continue
            digest = _canonical_hash(channel, record, required)
            if digest in seen:
                report.duplicates += 1
                continue
            seen.add(digest)
            valid_rows.append(record)
            valid_lines.append(line)
            valid_hashes.append(digest)

        if not valid_rows:
            report.total += len(chunk)
            continue

        existing = _existing_hashes(valid_hashes)
        to_insert = []
        for record, line, digest in zip(valid_rows, valid_lines, valid_hashes):
            if digest in existing:
                report.duplicates += 1
                continue
            to_insert.append((record, line, digest))

        if not to_insert:
            report.total += len(chunk)
            continue

        try:
            frame, features, scored = _score_chunk(
                channel, [item[0] for item in to_insert], etat
            )
        except Exception:
            # Repli ligne par ligne pour isoler les lignes non scorables.
            frame = pd.DataFrame([item[0] for item in to_insert]).reset_index(drop=True)
            scored = pd.DataFrame(index=frame.index,
                                  columns=["score", "probability", "risk_level", "decision"])
            for i, (record, line, digest) in enumerate(to_insert):
                try:
                    single = _score_chunk(channel, [record], etat)[2].iloc[0]
                    scored.loc[i, ["score", "probability", "risk_level", "decision"]] = single[
                        ["score", "probability", "risk_level", "decision"]
                    ].to_numpy()
                except Exception as exc:
                    report.rejected += 1
                    _add_error(report, line, f"Scoring impossible : {type(exc).__name__}", record)
            if scored.empty or scored["decision"].isna().all():
                report.total += len(chunk)
                continue
            # Les lignes rejetées ne doivent pas être insérées.
            keep = scored["decision"].notna().to_numpy()
            to_insert = [item for item, ok in zip(to_insert, keep) if ok]
            frame = frame.loc[keep].reset_index(drop=True)
            scored = scored.loc[keep].reset_index(drop=True)
            features = sources.preparer_lignes(channel, frame, etat).reset_index(drop=True)

        for i, (record, line, digest) in enumerate(to_insert):
            try:
                amount = float(record.get(amount_col))
                external = None
                for col in ID_COLUMNS:
                    if record.get(col) not in (None, "") and not pd.isna(record.get(col)):
                        external = str(record.get(col)).strip()[:60]
                        break
                external_id = f"IMP-{external}" if external else f"IMP-{digest[:14].upper()}"
                # Un identifiant externe déjà présent est un doublon métier.
                if services.get_transaction_by_external(external_id):
                    report.duplicates += 1
                    continue
                tx_id = services.insert_transaction(
                    external_id=external_id,
                    channel=channel,
                    amount=amount,
                    score=float(scored["score"].iloc[i]),
                    probability=float(scored["probability"].iloc[i]),
                    risk_level=str(scored["risk_level"].iloc[i]),
                    decision=str(scored["decision"].iloc[i]),
                    occurred_at=db.now(),
                    model=model,
                    features={k: float(v) for k, v in features.iloc[i].to_dict().items()},
                    preview={
                        "source": "import",
                        "lot": report.batch_id,
                        "ligne": line,
                        **_preview(record, channel),
                    },
                    source_hash=digest,
                    import_batch_id=report.batch_id,
                )
                report.inserted += 1
                decision = str(scored["decision"].iloc[i])
                report.by_decision[decision] = report.by_decision.get(decision, 0) + 1
                if decision != "ACCEPT":
                    tx = services.get_transaction(tx_id)
                    services.create_alert(tx, actor, role, notify=False)
            except Exception as exc:
                report.rejected += 1
                _add_error(report, line, f"Insertion impossible : {type(exc).__name__}", record)

        report.total += len(chunk)

    if report.rejected and not report.errors:
        report.errors.append({"line": 0, "reason": "Lignes rejetées sans détail."})
    _finish_batch(report)
    db.record_audit(actor, role, "TRANSACTIONS_IMPORTED", channel, {
        "batch": report.batch_id, "total": report.total, "inserted": report.inserted,
        "duplicates": report.duplicates, "rejected": report.rejected,
        "status": report.status,
    })
    db.notify(
        actor, "Import terminé",
        f"{report.inserted} transaction(s) importée(s), {report.duplicates} doublon(s), "
        f"{report.rejected} rejet(s) sur {ml.CHANNELS[channel]['label']}.",
        "success" if report.status == "COMPLETED" else "warning",
    )
    return report


def _add_error(report: ImportReport, line: int, reason: str, record: dict) -> None:
    if len(report.errors) < MAX_ERROR_DETAILS:
        report.errors.append({"line": line, "reason": reason})
    if len(report.rejected_rows) < MAX_REJECTED_PREVIEW:
        report.rejected_rows.append({"line": line, "reason": reason, **record})


def _finish_batch(report: ImportReport) -> None:
    report.status = "COMPLETED" if report.status != "FAILED" else "FAILED"
    db.execute(
        "UPDATE import_batches SET total_rows = ?, inserted = ?, duplicates = ?, rejected = ?, "
        "status = ?, errors_json = ?, finished_at = ? WHERE id = ?",
        (report.total, report.inserted, report.duplicates, report.rejected, report.status,
         json.dumps(report.errors[:MAX_ERROR_DETAILS], ensure_ascii=False),
         db.now(), report.batch_id),
    )


def import_batches(limit: int = 20) -> pd.DataFrame:
    return db.query_df(
        "SELECT id, filename, channel, actor, total_rows, inserted, duplicates, rejected, "
        "status, created_at, finished_at FROM import_batches ORDER BY created_at DESC LIMIT ?",
        (int(limit),),
    )


def rejected_frame(report: ImportReport) -> pd.DataFrame:
    return pd.DataFrame(report.rejected_rows)
