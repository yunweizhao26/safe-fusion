import csv
import io
import subprocess
from pathlib import Path

ROOT = Path.cwd() / "artifacts/paper_evidence/transductive_analyses/thinning_and_scale/scale"

jobs = list(csv.DictReader((ROOT / "jobs.tsv").open(), delimiter="\t"))
output = subprocess.check_output(
    [
        "sacct",
        "-n",
        "-P",
        "-j",
        ",".join(j["job"] for j in jobs),
        "--format=JobIDRaw,JobName,State,Elapsed,ElapsedRaw,MaxRSS,TotalCPU,AllocCPUS,ReqMem,NodeList",
    ],
    text=True,
)
fields = [
    "job",
    "job_name",
    "state",
    "elapsed",
    "elapsed_seconds",
    "maxrss",
    "total_cpu",
    "cpus",
    "requested_memory",
    "nodes",
]
records = {r[0]: dict(zip(fields, r)) for r in csv.reader(io.StringIO(output), delimiter="|") if r}
resources = []
for job in jobs:
    row = dict(job)
    top = records.get(job["job"], {})
    batch = records.get(job["job"] + ".batch", {})
    row.update({key: top.get(key, "") for key in fields if key != "job"})
    row["maxrss"] = batch.get("maxrss", "")
    row["total_cpu"] = batch.get("total_cpu", top.get("total_cpu", ""))
    resources.append(row)
with (ROOT / "resources.csv").open("w") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(resources[0]))
    writer.writeheader()
    writer.writerows(resources)
