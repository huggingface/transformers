# Lightformer · cobertura y modelos pendientes

Seguimiento del recorrido de texto con pesos originales de Hugging Face, desde la tokenización hasta la generación greedy en FP32. El inventario cubre 27 checkpoints. Los tres de referencia son `Xenova/llama2.c-stories15M`, `HuggingFaceTB/SmolLM2-135M` y `Qwen/Qwen3.5-0.8B`. Los tres coinciden con Transformers en CPU y CUDA para los casos documentados. HIP compila para `gfx1030` y sigue pendiente de ejecución en AMD. [Revisiones, dispositivos y pruebas](native/README.md#generate-text-on-nvidia-or-amd-gpus)

## Componentes disponibles

| Ruta | Qué tenemos |
| --- | --- |
| Entrada y salida compartidas | Lector safetensors de archivo único o shards indexados, tokenización BPE para los perfiles comprobados, embeddings, proyección al vocabulario con pesos compartidos o independientes, selección greedy y parada por EOS. [Carga](native/src/transformers/core_model_loading.c) · [Tokenización](native/src/transformers/tokenization_bpe.c) · [Generación](native/src/transformers/generation/utils.c) |
| Decodificador Llama | RMSNorm, proyecciones Q/K/V y de salida, RoPE estándar, atención causal con caché KV, MLP con compuerta SiLU y conexiones residuales. El número de cabezas de consulta y KV se lee de la configuración. [Decodificador](native/src/transformers/modeling_utils.c) · [Atención](native/src/transformers/modeling_layers.c) |
| Decodificador de texto Qwen3.5 | Reutiliza las proyecciones, el MLP y la caché KV. Añade RMSNorm con escala `1 + peso`, normalización Q/K, RoPE parcial y compuerta de salida en las capas de atención completa. Las capas Gated DeltaNet mantienen su propio historial de convolución y estado recurrente. [Atención completa](native/src/transformers/modeling_layers.c) · [Gated DeltaNet](native/src/transformers/models/qwen3_5/modeling_qwen3_5.c) |

## Treinta checkpoints incorporados al recorrido de texto

Cada fila pasó los tres prompts de referencia en CPU y CUDA (RTX 4070 Ti). En cada ejecución coincidieron los IDs del prompt, todos los IDs generados y el texto decodificado. HIP sigue pendiente de ejecución en hardware AMD para las treinta filas.

| Checkpoint y configuración de referencia | Componentes que ya tenemos | Qué se comprobó con los pesos originales |
| --- | --- | --- |
| [HuggingFaceTB/SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M/blob/f8027fd0eaeea54caa13c31d31b9fdc459c38b49/config.json) | Decodificador Llama, atención agrupada (GQA), embeddings compartidos con la salida. | Generación con pesos BF16 y caché para 15 cabezas de consulta y 5 KV. |
| [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/blob/12fd25f77366fa6b3b4b768ec3050bf629380bac/config.json) | Decodificador del 135M, BPE y parada por EOS configurable. | Pesos BF16. Un prompt adicional con la plantilla oficial renderizada por Transformers produjo `2 + 2 = 4` y EOS (ID 2) en el octavo token en ambos backends. El CLI recibe el prompt ya formateado. |
| [TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T](https://huggingface.co/TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T/blob/59f6f375b26bde864a6ca194a9a3044570490064/config.json) | Llama con GQA, carga de embeddings y de `lm_head.weight` independientes. | Dos tensores FP32 independientes de forma `[32000, 2048]`. Coincidencia de tokenización y generación con 32 cabezas de consulta y 4 KV, incluidos acentos y espacios repetidos. |
| [Qwen/Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base/blob/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68/config.json) | Decodificador híbrido del 0.8B, convolución causal, Gated DeltaNet y atención completa. | Decodificación incremental con los pesos Base (BF16 y FP32 en el decodificador), historial de convolución, estado recurrente y caché KV. |
| [HuggingFaceTB/SmolLM2-1.7B](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B/blob/effd688a12921b4cc83e3312b6feb579f70f9c71/config.json) | Llama con RoPE configurable y atención con una cabeza KV por cabeza de consulta (MHA). | Pesos BF16 promovidos a FP32 y generación con las 32 cabezas de consulta y 32 KV. |
| [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/config.json) | Gated DeltaNet, atención completa, normalización y proyecciones del decodificador Qwen3.5. | Ancho oculto 2048, pesos BF16 y FP32 del decodificador, proyecciones y estados de las capas híbridas durante la generación. |
| [Qwen/Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/060db6499f32faf8b98477b0a26969ef7d8b9987/config.json) | Decodificador Qwen2, atención agrupada 14/2. | Sesgo en Q/K/V, proyección de salida sin sesgo, embeddings BF16. |
| [Qwen/Qwen2.5-Coder-0.5B](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B/blob/8123ea2e9354afb7ffcc6c8641d1b2f5ecf18301/config.json) | Mismo adaptador Qwen2 y dimensiones que el modelo base. | Pesos Coder BF16 y un cuarto prompt con código, sangría y saltos de línea. |
| [Qwen/Qwen1.5-0.5B](https://huggingface.co/Qwen/Qwen1.5-0.5B/blob/8f445e3628f3500ee69f24e1303c9f10f5342a39/config.json) | Adaptador Qwen2 con atención 16/16. | Una cabeza KV por cabeza de consulta y ancho oculto 1024. |
| [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/config.json) | Qwen3, RMSNorm directa por cabeza en Q/K y atención densa. | 16 cabezas de consulta, 8 KV y head_dim explícito de 128. |
| [HuggingFaceTB/SmolLM-135M](https://huggingface.co/HuggingFaceTB/SmolLM-135M/blob/1d461723eec654e65efdc40cf49301c89c0c92f4/config.json) | Decodificador Llama y RoPE estándar. | Embeddings FP32 y rope_theta de 10000. |
| [HuggingFaceTB/SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/blob/a10cc1512eabd3dde888204e902eca88bddb4951/config.json) | Decodificador Llama de SmolLM2-360M. | Pesos Instruct BF16. Con la plantilla oficial renderizada externamente, ambos backends generaron `2+2 = 4` y EOS (ID 2). |
| [Qwen/Qwen2-0.5B](https://huggingface.co/Qwen/Qwen2-0.5B/blob/91d2aff3f957f99e4c74c962f2f408dcc88a18d8/config.json) | Decodificador Qwen2, 14 cabezas de consulta y 2 KV. | Embeddings BF16, ancho oculto 896. |
| [Qwen/Qwen2-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2-0.5B-Instruct/blob/c540970f9e29518b1d8f06ab8b24cba66ad77b6d/config.json) | Decodificador Qwen2, 14 cabezas de consulta y 2 KV. | Embeddings BF16, ancho oculto 896. Prompt con la plantilla oficial del checkpoint. |
| [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/config.json) | Decodificador Qwen2, 14 cabezas de consulta y 2 KV. | Embeddings BF16, ancho oculto 896. Prompt con la plantilla oficial del checkpoint. |
| [Qwen/Qwen2.5-Coder-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct/blob/ea3f2471cf1b1f0db85067f1ef93848e38e88c25/config.json) | Decodificador Qwen2, 14 cabezas de consulta y 2 KV. | Embeddings BF16, ancho oculto 896. Prompt con la plantilla oficial del checkpoint. Prueba adicional con código indentado. |
| [HuggingFaceTB/SmolLM-360M](https://huggingface.co/HuggingFaceTB/SmolLM-360M/blob/59f7ef243ee09a72cbc14cb054393a3e3b771d41/config.json) | Decodificador Llama, 15 cabezas de consulta y 5 KV. | Embeddings F32, ancho oculto 960. |
| [HuggingFaceTB/SmolLM-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM-135M-Instruct/blob/b5f4b394abe60fe0e4d666139e57bfce520302a9/config.json) | Decodificador Llama, 9 cabezas de consulta y 3 KV. | Embeddings BF16, ancho oculto 576. Prompt con la plantilla oficial del checkpoint. |
| [Xenova/llama2.c-stories110M](https://huggingface.co/Xenova/llama2.c-stories110M/blob/9a520bc089ff2385c93d8b7bcb70d34e270d8d98/config.json) | Adaptador `llama`, 12 cabezas de consulta y 12 KV. Reutiliza RoPE y la salida ligada a los embeddings. | Embeddings F32, ancho oculto 768. |
| [HuggingFaceTB/SmolLM-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM-360M-Instruct/blob/f208704b329bb362d3df06b0da251075b17ab7b0/config.json) | Adaptador `llama`, 15 cabezas de consulta y 5 KV. Reutiliza la atención agrupada y el MLP SiLU. | Embeddings BF16, ancho oculto 960. Prueba adicional con la plantilla oficial. |
| [Qwen/Qwen1.5-0.5B-Chat](https://huggingface.co/Qwen/Qwen1.5-0.5B-Chat/blob/4d14e384a4b037942bb3f3016665157c8bcb70ea/config.json) | Adaptador `qwen2`, 16 cabezas de consulta y 16 KV. Reutiliza el sesgo Q/K/V y la penalización por repetición de 1,1. | Embeddings BF16, ancho oculto 1024. Prueba adicional con la plantilla oficial. |
| [Qwen/Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base/blob/da87bfb608c14b7cf20ba1ce41287e8de496c0cd/config.json) | Adaptador `qwen3`, 16 cabezas de consulta y 8 KV. Reutiliza la normalización directa de Q/K por cabeza. | Embeddings BF16, ancho oculto 1024. |
| [TinyLlama/TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0/blob/fe8a4ea1ffedaf415f4da2f062534de366a451e6/config.json) | Adaptador `llama`, 32 cabezas de consulta y 4 KV. Reutiliza la proyección de salida con pesos independientes. | Embeddings BF16, ancho oculto 2048. Prueba adicional con la plantilla oficial. |
| [Qwen/Qwen2.5-Math-1.5B](https://huggingface.co/Qwen/Qwen2.5-Math-1.5B/blob/4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2/config.json) | Adaptador `qwen2`, 12 cabezas de consulta y 2 KV. Reutiliza las proyecciones Q/K/V con sesgo y la atención agrupada. Se comprobó además el prompt algebraico `If 3x + 7 = 22, then x =`. | Embeddings BF16, ancho oculto 1536. |
| [Qwen/Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B/blob/8faed761d45a263340a0528343f099c05c9a4323/config.json) | Qwen2, 12 cabezas de consulta y 2 KV. | Embeddings BF16, ancho 1536. |
| [Qwen/Qwen2.5-Coder-1.5B](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B/blob/df3ce67c0e24480f20468b6ef2894622d69eb73b/config.json) | Qwen2, 12 cabezas de consulta y 2 KV. | Embeddings BF16, ancho 1536. Prompt de código indentado con Unicode. |
| [HuggingFaceTB/SmolLM-1.7B](https://huggingface.co/HuggingFaceTB/SmolLM-1.7B/blob/d7449ff7241c863f3e8accc475155f0f97afa011/config.json) | Llama, 32 cabezas de consulta y 32 KV. | Embeddings F32, ancho 2048. Carga desde el índice y los dos shards originales. |
| [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/989aa7980e4cf806f80c7fef2b1adb7bc71aa306/config.json) | Qwen2, 12 cabezas de consulta y 2 KV. | Embeddings BF16, ancho 1536. Prompt con la plantilla oficial renderizada antes de la inferencia. |
| [Qwen/Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct/blob/2e1fd397ee46e1388853d2af2c993145b0f1098a/config.json) | Qwen2, 12 cabezas de consulta y 2 KV. | Embeddings BF16, ancho 1536. Prompt con la plantilla oficial renderizada antes de la inferencia. |
| [Qwen/Qwen2.5-Math-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Math-1.5B-Instruct/blob/aafeb0fc6f22cbf0eaeed126eff8be45b0360a35/config.json) | Qwen2, 12 cabezas de consulta y 2 KV. | Embeddings BF16, ancho 1536. Prompt con la plantilla oficial renderizada antes de la inferencia. RoPE con base 10000. |

Para repetir la prueba adicional de Qwen2.5-Coder (base e Instruct), pasar el siguiente texto como un único argumento `--prompt` a [check_generation.py](native/tests/check_generation.py), con un salto de línea final:

```python
def café(x):
    return x**2  # 42
```

Para SmolLM2-360M-Instruct, Qwen2-0.5B-Instruct, Qwen2.5-0.5B-Instruct, Qwen2.5-Coder-0.5B-Instruct y SmolLM-135M-Instruct se usó un mensaje de usuario con el contenido `What is 2+2? Answer with one digit.`, renderizado con `apply_chat_template(tokenize=False, add_generation_prompt=True)`, y un límite de 32 tokens nuevos.

Para SmolLM-360M-Instruct, Qwen1.5-0.5B-Chat y TinyLlama-1.1B-Chat-v1.0 se comparó el mismo mensaje con la plantilla oficial de cada checkpoint y hasta 16 tokens nuevos.

Para las tres variantes Instruct de Qwen2.5 de 1.5B se usó ese mismo mensaje con la plantilla de cada checkpoint y hasta 16 tokens nuevos. Para Qwen2.5-Coder-1.5B base se añadió el ejemplo de código anterior. La referencia FP32 de Transformers se ejecutó en CPU para Qwen2.5-1.5B base y en CUDA para los otros cinco checkpoints de esta tanda (`--reference-device cuda`).

## Integridad de los pesos y memoria

Se verificaron pesos, configuración, índice de shards y archivos de tokenización contra la revisión enlazada de cada repositorio. El verificador compara los archivos LFS mediante SHA-256 y los demás mediante su identificador de blob Git. SmolLM-1.7B distribuye sus pesos en dos shards. Se registró el hash de cada archivo. [Verificador](native/tests/verify_checkpoint.py) · [Comandos](native/README.md#reproduce-a-pinned-checkpoint-comparison)

| Checkpoint | SHA-256 del archivo de pesos |
| --- | --- |
| SmolLM2-360M | `7aaff6661428bed033abba9522bec81938678642cca3181fe752b6ca9e1e540f` |
| SmolLM2-135M-Instruct | `5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c` |
| TinyLlama-1.1B-intermediate-step-1431k-3T | `9dc1c1a8c6b29e153dea7aaf2ed6c4d242163489add0e7c14c23889745437be4` |
| Qwen3.5-0.8B-Base | `c2b1e5a17d9c1e27685d92ed9b382911ebb99955ecd89052d1721241adfbab6c` |
| SmolLM2-1.7B | `1193528982f4ac0c0b707ce36fd7dc03a0ef6f3e1a432deb886dce2e90c300c0` |
| Qwen3.5-2B | `aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1` |
| Qwen2.5-0.5B | `88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342` |
| Qwen2.5-Coder-0.5B | `aff8914ec707fcaf9e2d4dc97197cded50b1c63e1d3a7a82e56f54d83ea47f80` |
| Qwen1.5-0.5B | `a88bcf41b3fa9a20031b6b598abc11f694e35e0b5684d6e14dbe7e894ebbb080` |
| Qwen3-0.6B | `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b` |
| SmolLM-135M | `c7a387d6fe81ca6dd304aeb809bda3932ff1bbef3ca41c9484502f2f448dc093` |
| SmolLM2-360M-Instruct | `e6bffe7435d7ddc10fd3b9a9efd429dafbacb1cb17015fb5562664e7532bf86e` |
| Qwen2-0.5B | `9cd8fc8c85a197b8c551d6b931b5709fe2611889d6b44945876472fecdf77cad` |
| Qwen2-0.5B-Instruct | `130282af0dfa9fe5840737cc49a0d339d06075f83c5a315c3372c9a0740d0b96` |
| Qwen2.5-0.5B-Instruct | `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe` |
| Qwen2.5-Coder-0.5B-Instruct | `f9523886352217ded3aeeef552b381af79d568c6d49a4b9e423288cea56b0a44` |
| SmolLM-360M | `e91f05d8506ee5efbd8c0fbfc1799c49af2b2f2cce824bc2d801d5af2a716cc2` |
| SmolLM-135M-Instruct | `c1464c9ebccc6fb497aa4ccc8d74d29b33f9a9eddc4638a4575719357f532f2d` |
| llama2.c-stories110M | `d6b96bbe426485464dfa538e34c433b6e84aa91402f6b51d68313949e9d54dd8` |
| SmolLM-360M-Instruct | `7f841de9bf656ea5af3c8d89e5647ee0f39121b28adf4202d1eec02f69619c5e` |
| Qwen1.5-0.5B-Chat | `72453a8ccb338811935ab95a3a6ffa86b586807bf5b3dc327f28b5389b5636e6` |
| Qwen3-0.6B-Base | `cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba` |
| TinyLlama-1.1B-Chat-v1.0 | `6e6001da2106d4757498752a021df6c2bdc332c650aae4bae6b0c004dcf14933` |
| Qwen2.5-Math-1.5B | `f7aa8d665ab44d3b461bed742fe93cdcedc15d2e31e50dc372c126e6f720857b` |
| Qwen2.5-1.5B | `a961db72e75d52b18e6b0c9d379e51a26973b233385e0e127fdda7d648aec796` |
| Qwen2.5-Coder-1.5B | `535485b26038ac24f4e8a86e1a73ed417d8992e3192f6305b7fcc4fb92efa210` |
| SmolLM-1.7B · `model-00001-of-00002.safetensors` | `e1ef4c6932383bd292ceead0ef7c0a02d80fc6cf8789dead997cdd4a24b82a9b` |
| SmolLM-1.7B · `model-00002-of-00002.safetensors` | `06405597b1023a8d70ed869e54a78c61fa8422b9eb52776bba63d7e5b2b56696` |
| Qwen2.5-1.5B-Instruct | `dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee` |
| Qwen2.5-Coder-1.5B-Instruct | `c1b9b30e907950516ba3c646bdf570d8084c25a6410a0cdca80cf04b11bc13a8` |
| Qwen2.5-Math-1.5B-Instruct | `08faf1e950173bb44c11d26df28c55da7237dc55c77dbc1cbae4a5d7584540d9` |

Máximos observados durante los tres prompts con hasta 16 tokens nuevos. RAM corresponde a la marca máxima de memoria residente del proceso CPU. VRAM corresponde al uso total de la tarjeta informado por `nvidia-smi`, incluido el escritorio. Muestreo aproximado cada 250 ms.

| Modelo | RAM del ejecutable CPU | VRAM total observada |
| --- | ---: | ---: |
| SmolLM2-1.7B | 6.40 GiB | 8.32 GiB |
| Qwen3.5-2B | 7.08 GiB | 8.97 GiB |

**Componentes pendientes de alcance más amplio.** Para entrada multimodal en Qwen3.5 faltan el procesamiento de imágenes o vídeo, el codificador visual y la integración de sus representaciones en la secuencia. Para repartir cualquiera de estos modelos entre CPU y GPU falta el offloading por capas. La generación de texto actual mantiene el decodificador completo en el dispositivo elegido.

## Cuándo marcar un checkpoint como verificado

Registrar por separado la revisión exacta de los pesos, el backend y el dispositivo. Comparar con Transformers los IDs del prompt, los IDs generados y el texto decodificado en los tres prompts documentados, con hasta 16 tokens nuevos. Ejecutar también las pruebas de EOS y límite de contexto. Al incorporar un checkpoint, repetir la regresión de los anteriores. [Comparación con Transformers](native/tests/check_generation.py) · [Pruebas de generación](native/tests/test_generate_cli.py) · [Comandos reproducibles](native/README.md#generate-text-on-nvidia-or-amd-gpus)
