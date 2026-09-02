# VoxType

O VoxType transforma texto digitado em um microfone virtual no Linux. Ele foi
feito para PipeWire com a camada PulseAudio, sem substituir o microfone físico e
sem iniciar automaticamente com o sistema.

## Início rápido

```bash
cd /home/shira/VoxType
./voxtype start
./voxtype talk
```

O VoxType não muda de forma intencional as capturas que já estavam abertas. Para
ligar explicitamente o Discord ao microfone virtual:

```bash
./voxtype connect discord
```

Para voltar imediatamente ao microfone físico padrão:

```bash
./voxtype disconnect discord
```

Também é possível selecionar **VoxType Microphone** manualmente como dispositivo
de entrada no Discord, Brave ou outro aplicativo. Tudo o que for enviado por
`voxtype say` ou pelo modo `talk` chegará ao aplicativo conectado como áudio de
microfone.

Para falar uma frase diretamente:

```bash
./voxtype say "Olá, estou falando pelo teclado."
./voxtype say teto "Horas de intensa pesquisa científica!"
./voxtype say lula "Companheiros, hoje tem meme na call!"
./voxtype say chines "O verdadeiro mestre aprende até com os próprios erros."
./voxtype say --profile anime "Olá, agora esta é a voz escolhida."
./voxtype say --profile robo "Protocolo iniciado."
./voxtype say --profile radio --hear "Teste de comunicação."
```

Nesta instalação, cada frase também toca na saída de som atual para você ouvir
o que foi dito. Use `--no-hear` quando quiser enviar a voz somente ao microfone
virtual. A opção `--hear` permite ativar o retorno explicitamente em outras
configurações.

Todos os perfis são normalizados para -15 LUFS, com pico limitado a -1,5 dBFS,
para manter volume consistente em chamadas sem clipar.

Para abrir uma janela simples de digitação:

```bash
./voxtype gui
```

Para gerar uma prévia local sem enviar nada ao microfone virtual ou à call:

```bash
./voxtype render --profile humana -o previa.wav \
  "Esta frase será salva, mas não será reproduzida."
mpv previa.wav
```

## Perfis

- `clara`: voz local sem efeito forte;
- `bot`: sintética suave e inteligível;
- `robo`: efeito eletrônico mais evidente;
- `radio`: faixa estreita de comunicação;
- `anime`: perfil padrão desta instalação; usa a voz neural japonesa
  `jf_alpha` do Kokoro falando português. É uma voz original, sem tentar imitar
  personagem. A variante B escolhida pelo usuário mantém `jf_alpha` pura e
  preserva sua soltura vocal no fim das frases. A prosódia `natural` mantém a
  entrada em um único contexto, localiza intervalos silenciosos e acrescenta
  somente pausas e grupos de respiração. Ela não mistura vozes nem ressintetiza
  pitch ou velocidade com PSOLA. O modo opcional `expressive` recupera essas
  curvas para comparação; `off` entrega diretamente a voz pura do Kokoro.
- `teto`: usa a mesma voz-base e depois converte o timbre com o modelo RVC
  Teto-UTAU escolhido pela comparação com o vídeo de referência. Seu tratamento
  anterior de pontuação foi preservado separadamente. O ajuste fixado é o da
  primeira amostra: tom original e índice `0,75`. Também pode ser chamado
  diretamente com `voxtype say teto "texto"`.
- `lula`: paródia sintética masculina. Usa o Piper brasileiro como base e o
  converte com um modelo RVC v2 de 40 kHz. O ajuste padrão mantém tom e tempo
  originais, índice `0,80` e a pontuação natural do Piper. Pode ser chamado com
  `voxtype say lula "texto"`.
- `chines`: aproxima localmente o timbre da narração do meme “Sabedoria
  Chinesa” presente em `/home/shira/Vídeos/Download.mp4`. A música foi separada
  com Demucs e 8,95 s de fala viraram a referência privada
  `models/chines-meme/reference.wav`. O YourTTS clona essa referência e gera
  português diretamente; use `voxtype say chines "texto"`.
- `humana`: usa a voz neural brasileira Piper e recua para `clara` se o modelo
  local não estiver disponível.

Veja a lista no terminal com `./voxtype profiles`. Todos os motores funcionam
sem internet depois de instalados; os perfis simples usam `espeak-ng` como base
ou fallback em português brasileiro.

Exemplos de entonação no perfil padrão:

```bash
voxtype say "Você realmente fez isso?"
voxtype say "Você realmente fez isso!"
```

## Vozes neurais locais

Kokoro, Piper, RVC e YourTTS ficam inteiramente locais: o texto digitado não é
enviado a um serviço externo. O perfil padrão `anime` usa Kokoro com a voz
`jf_alpha`; `teto` passa essa fala pelo conversor Teto-UTAU; `lula` converte a
voz-base masculina do Piper; `chines` usa o clone local da referência do vídeo;
e `humana` usa o Piper sem conversão. A configuração ativa fica em
`~/.config/voxtype/config`:

```ini
PIPER_BIN=/home/shira/VoxType/.venv/bin/piper
PIPER_PYTHON=/home/shira/VoxType/.venv/bin/python
PIPER_MODEL=/home/shira/VoxType/models/pt_BR-faber-medium.onnx
KOKORO_PYTHON=/home/shira/VoxType/.venv-kokoro/bin/python
KOKORO_CACHE=/home/shira/VoxType/models/kokoro-cache
KOKORO_REPO=hexgrad/Kokoro-82M
KOKORO_VOICE=jf_alpha
KOKORO_THREADS=4
KOKORO_BACKEND=onnx
KOKORO_ONNX_PYTHON=/home/shira/VoxType/.venv-kokoro-onnx/bin/python
KOKORO_ONNX_MODEL=/home/shira/VoxType/models/kokoro-onnx/kokoro-v1.0.onnx
KOKORO_ONNX_VOICES=/home/shira/VoxType/models/kokoro-onnx/voices-v1.0.bin
ANIME_PROSODY=natural
ANIME_SUPPORT_VOICE=pf_dora
ANIME_BLEND_WEIGHT=0
RVC_PYTHON=/home/shira/VoxType/.venv-rvc/bin/python
YOURTTS_PYTHON=/home/shira/VoxType/.venv-rvc/bin/python
YOURTTS_MODEL_DIR=/home/shira/VoxType/models/yourtts-cache/tts/tts_models--multilingual--multi-dataset--your_tts
YOURTTS_REFERENCE=/home/shira/VoxType/models/chines-meme/reference.wav
YOURTTS_THREADS=4
NEURAL_CPU_AFFINITY=0,2,4,6
RVC_THREADS=4
RVC_PADDING_MS=120
LULA_RVC_MODEL=/home/shira/VoxType/models/lula-rvc/Lula.pth
LULA_RVC_INDEX=/home/shira/VoxType/models/lula-rvc/added_IVF502_Flat_nprobe_1_Lula_v2.index
LULA_RVC_INDEX_RATE=0.80
LULA_RVC_PITCH=0
LULA_RVC_RMS_MIX_RATE=0.25
LULA_RVC_PROTECT=0.33
LULA_TEMPO=1.0
DEFAULT_PROFILE=anime
DEFAULT_HEAR=yes
ESPEAK_VOICE=pt-br
```

`ANIME_PROSODY=off` desativa as pausas adicionais. `expressive` ativa novamente
as curvas PSOLA de velocidade e pitch. Uma mistura pt-BR ainda pode ser testada
com `ANIME_BLEND_WEIGHT=0.15`, mas o padrão aprovado é `0`; Teto também continua
usando a Alpha pura.

Para usar:

```bash
./voxtype say "Agora esta é a voz neural japonesa escolhida."
./voxtype say teto "Agora esta é a voz Teto escolhida."
./voxtype say lula "Agora esta é a voz de paródia escolhida."
./voxtype say chines "Agora esta é a voz do meme de sabedoria chinesa."
./voxtype say --profile humana "Agora esta é a voz neural brasileira."
```

Na primeira frase de cada motor, o VoxType carrega o modelo correspondente. Ele
permanece residente em um socket Unix privado para acelerar as próximas
respostas, sem abrir porta TCP. Quando o gerenciador de usuário do systemd está
disponível, Piper, Kokoro, RVC e YourTTS rodam em unidades transitórias com swap
desativado somente para esses processos; isso impede que uma frase precise
recarregar o modelo do disco. Teto e Lula compartilham o mesmo HuBERT e daemon
RVC. O perfil `chines` usa um daemon separado porque sintetiza diretamente a
fala em vez de converter outro perfil. O controle manual é:

```bash
./voxtype daemon status
./voxtype daemon status kokoro
./voxtype daemon status rvc
./voxtype daemon status yourtts
./voxtype daemon stop all
```

`./voxtype stop` também encerra os quatro motores neurais. O primeiro uso de
`teto` ou `lula` carrega os modelos e o HuBERT em memória; as frases seguintes
reutilizam o socket Unix privado e evitam esse carregamento inicial. O primeiro
uso de `chines` leva cerca de 13 s para carregar; depois disso, as frases de
validação levaram de 1,3 a 1,8 s e o daemon ocupou aproximadamente 1,25 GB de
RAM.

O YourTTS usado pelo perfil `chines` está sob CC BY-NC-ND 4.0; trate o perfil
como uso pessoal e não comercial. Os hashes do modelo, do encoder e da
referência são fixados antes da carga para detectar substituições inesperadas.

O modelo Lula veio da revisão fixa `aa965ac87430c4d43f7cce3e17e67e96719b7504`
do repositório comunitário `LH6582/Lula`. Os arquivos são aceitos apenas quando
os hashes SHA-256 fixados no VoxType conferem, e o checkpoint é aberto com o
carregador restrito a pesos. O perfil é identificado como paródia sintética e
não altera o texto digitado nem acrescenta falas políticas automaticamente.

## Controle e reversão

```bash
./voxtype status
./voxtype stop
```

`stop` descarrega apenas os dois módulos criados pelo próprio VoxType. O estado
fica no diretório temporário da sessão do usuário e desaparece ao reiniciar o
PipeWire ou encerrar a sessão. As unidades de usuário são transitórias e não são
habilitadas para iniciar com o sistema.

Ao criar o dispositivo, o VoxType fotografa as rotas de captura existentes e as
restaura caso o PipeWire tente migrá-las para o novo microfone. Ainda assim, um
aplicativo pode guardar sua própria preferência; use `disconnect discord` para
uma reversão explícita. Se o dispositivo não aparecer, reabra a lista de
microfones ou reinicie somente esse aplicativo. No Discord, desative o ganho
automático se ele cortar demais os perfis `bot` ou `robo`.
