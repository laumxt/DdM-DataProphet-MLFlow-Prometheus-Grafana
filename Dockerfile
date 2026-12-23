FROM continuumio/miniconda3

WORKDIR /app

COPY dataprophet/environment.yml .

RUN conda env create -f environment.yml && conda clean -afy

COPY dataprophet/ .

CMD ["conda", "run", "--no-capture-output", "-n", "DdM", "python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
