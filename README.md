# Fine-tuning QLoRA multimodal: tickets → JSON fijo

Proyecto 13 del máster de AI Engineering de thePower.

Le enseño a un modelo de visión pequeño a leer la foto de un ticket y contestar siempre con el mismo JSON, sin explicárselo en la pregunta:

```json
{"comercio": "RADIO TAXI MADRID", "fecha": "15/11/2026", "total": 96.15}
```

Todo está en un notebook, `finetuning_lora_tickets.ipynb`, ejecutado en una GPU gratuita de Kaggle (T4).

## Cómo lo he hecho

- **Modelo:** `SmolVLM-256M-Instruct`, un modelo multimodal (imagen + texto) de 256 millones de parámetros.
- **Dataset:** 30 tickets que genero con código, para saber exactamente qué tiene que contestar el modelo. 20 son para entrenar y 10 para examinarlo; esos 10 no los ve durante el entrenamiento. Cada ejemplo es la imagen, la pregunta (siempre "Extrae los datos del ticket.") y la respuesta en JSON.
- **QLoRA:** cargo el modelo cuantizado a 4 bits y entreno solo un adapter LoRA (r=16) en la atención del modelo de lenguaje. La parte de visión no se toca. Son 1,8 millones de parámetros entrenables, el 0,71 % del modelo.
- **Entrenamiento:** 10 épocas con lotes de 2, lr 2e-4. El modelo solo aprende de la respuesta: la pregunta y los tokens de la imagen no cuentan en el loss.

![Tickets del dataset](capturas/dataset-tickets.png)

## Resultado

El entrenamiento tardó 293 segundos en la T4, con 7,75 GB de memoria como máximo. El loss baja de 1,37 a 0,005:

![Loss del entrenamiento](capturas/loss-entrenamiento.png)

Los mismos 10 tickets de prueba, con la misma pregunta, antes y después:

| | Formato JSON correcto | Datos exactos |
|---|---|---|
| Modelo base | 0/10 | 0/10 |
| Modelo ajustado | 10/10 | 10/10 |

La misma pregunta respondida por los dos modelos:

```
CORRECTO : {"comercio": "RADIO TAXI MADRID", "fecha": "15/11/2026", "total": 96.15}
BASE     : Radio Taxi Madrid NIF B-62664205
           Fecha: 15/11/2026
           Hora: 14:25
           Base: 79.46 EUR
           IVA: 16.6
AJUSTADO : {"comercio": "RADIO TAXI MADRID", "fecha": "15/11/2026", "total": 96.15}
```

## Qué he aprendido

El modelo base ya sabía leer el ticket bastante bien, pero lo contaba en texto suelto y cada vez de una manera, y a veces leía mal ("Liberación ALBA" en vez de "LIBRERIA ALBA"). Con solo 20 ejemplos, LoRA no le enseña a ver mejor: le enseña a contestar siempre igual. Eso es justo lo que hace falta cuando la respuesta la va a leer otro programa, como una hoja de cálculo o una base de datos.

Los tickets son sintéticos y muy parecidos entre sí, así que con fotos reales seguramente fallaría más. El siguiente paso sería meter tickets reales en el dataset. Y aunque el JSON salga perfecto, el total lo seguiría comprobando con código.

## Cómo ejecutarlo

En Kaggle: *File → Import Notebook* con `finetuning_lora_tickets.ipynb`, *Settings → Accelerator: GPU T4 x2* e *Internet: On*, y *Run All*. Tarda unos 10 minutos en total. También funciona en Colab con una GPU T4.
