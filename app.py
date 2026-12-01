# Dibuja la operación - TSI503. Versión ligera.
# MediaPipe y canvas funcionan en el navegador; Python solo comprueba y guarda.
import os, json, time, uuid, base64, io, html, traceback
from pathlib import Path
from collections import deque
import numpy as np
import pandas as pd
import gradio as gr

ANCHO, ALTO = 640, 400
MIN_PUNTOS = 4
CONFIANZA_NUMERO = .55
VENTANA_SUAVIZADO = 3  # Cambiar para la sustentación.
NIVELES = {1: ('Suma','+',[(7,5),(3,4),(8,6),(9,8),(5,5)]),
           2: ('Resta','−',[(9,4),(15,3),(8,8),(20,7),(12,5)]),
           3: ('Multiplicación','×',[(2,3),(3,4),(4,5),(5,5),(2,8)]),
           4: ('División','÷',[(12,3),(20,2),(18,3),(24,4),(36,3)])}
OPERACIONES = [(n,a,b,[a+b,a-b,a*b,a//b][n-1])
               for n,(_,_,pares) in NIVELES.items() for a,b in pares]
COLUMNAS = ['operacion','nivel','intento','esperada','respuesta','confianza','modo','acierto','segundos','trazos','puntos']
RESUMEN = ['nivel','intentos','evaluados','aciertos','porcentaje','segundos_promedio']
CARPETA = Path('metricas')

def nueva_sesion():
    return dict(id=uuid.uuid4().hex, indice=0, intento=1, revelada=False,
                historial=[], inicio=time.monotonic(), mensaje='Dibuja o escribe la respuesta.', ack=0, modo=0)

def guardar(s):
    # DataFrame de intentos y resumen por nivel: ¿qué nivel necesita más práctica?
    df=pd.DataFrame(s['historial'], columns=COLUMNAS)
    filas=[]
    for n in NIVELES:
        g=df[df['nivel']==n]; e=g[g['acierto']>=0]; bien=int((e['acierto']==1).sum())
        filas.append([n,len(g),len(e),bien,round(100*bien/len(e),2) if len(e) else -1,
                      round(float(g['segundos'].mean()),2) if len(g) else 0])
    resumen=pd.DataFrame(filas,columns=RESUMEN)
    CARPETA.mkdir(exist_ok=True)
    ruta=CARPETA/f"sesion_{s['id']}.json"
    datos={'operaciones_completadas':s['indice'],'total_operaciones':len(OPERACIONES),
           'intentos':json.loads(df.to_json(orient='records')),'por_nivel':json.loads(resumen.to_json(orient='records'))}
    ruta.write_text(json.dumps(datos,indent=2,allow_nan=False),encoding='utf-8')
    return df,resumen,str(ruta.resolve())

def normalizar_digito(imagen):
    import cv2
    ys,xs=np.where(imagen>30)
    if not len(xs): return None
    recorte=imagen[ys.min():ys.max()+1,xs.min():xs.max()+1]
    h,w=recorte.shape
    # Conservamos la proporción y centramos el dígito en un cuadro de 28 x 28.
    escala=20/max(h,w)
    w2,h2=max(1,round(w*escala)),max(1,round(h*escala))
    reducido=cv2.resize(recorte,(w2,h2),interpolation=cv2.INTER_AREA if escala<1 else cv2.INTER_LINEAR)
    cuadro=np.zeros((28,28),dtype=np.uint8)
    x,y=(28-w2)//2,(28-h2)//2
    cuadro[y:y+h2,x:x+w2]=reducido
    return cuadro


def caracteristicas(imagen):
    import cv2
    hog=cv2.HOGDescriptor((28,28),(14,14),(7,7),(7,7),9)
    return hog.compute(np.ascontiguousarray(imagen,dtype=np.uint8)).ravel()


# Pesos entrenados previamente con sklearn digits y ejemplos sintéticos.
# Se incluyen como datos comprimidos; no se descarga ni se entrena al ejecutar.
PESOS = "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"

class Reconocedor:
    def __init__(self):
        with np.load(io.BytesIO(base64.b64decode(PESOS)),allow_pickle=False) as datos:
            self.coef = datos['coef']
            self.intercept = datos['intercept']
            self.classes_ = datos['classes']

    def predict_proba(self, X):
        logits = np.asarray(X) @ self.coef.T + self.intercept
        logits -= logits.max(axis=1,keepdims=True)
        exp = np.exp(logits)
        return exp / exp.sum(axis=1,keepdims=True)


def separar_digitos(trazos):
    import cv2
    # Usamos solamente los puntos dibujados, no los fotogramas de la cámara.
    img=np.zeros((ALTO,ANCHO),dtype=np.uint8)
    puntos=[p for t in trazos for p in t]
    if len(puntos)<MIN_PUNTOS: return []
    p=np.asarray(puntos)
    extension=max(np.ptp(p,axis=0))
    if extension<12: return []
    grosor=max(2,min(12,round(np.ptp(p[:,1])*.065)))
    for trazo in trazos:
        if len(trazo)==1: cv2.circle(img,tuple(trazo[0]),max(1,grosor//2),255,-1)
        elif trazo: cv2.polylines(img,[np.asarray(trazo,dtype=np.int32)],False,255,grosor,cv2.LINE_AA)
    # Un espacio vertical separa dos dígitos; los trazos de un dígito pueden ser múltiples.
    ocupadas=np.where(np.any(img>30,axis=0))[0]
    if not len(ocupadas): return []
    cortes=np.where(np.diff(ocupadas)>max(3,grosor//2))[0]+1
    grupos=np.split(ocupadas,cortes)
    if not 1<=len(grupos)<=2: return []
    resultado=[]
    for grupo in grupos:
        recorte=img[:,grupo[0]:grupo[-1]+1]
        if np.count_nonzero(recorte>30)<10: return []
        digito=normalizar_digito(recorte)
        if digito is None: return []
        resultado.append(digito)
    return resultado


def reconocer_dibujo(trazos,modelo):
    digitos=separar_digitos(trazos)
    if not digitos or modelo is None: return None,0.0
    probs=modelo.predict_proba(np.array([caracteristicas(d) for d in digitos]))
    indices=np.argmax(probs,axis=1)
    numero=int(''.join(str(int(modelo.classes_[i])) for i in indices))
    confianza=float(np.min(np.max(probs,axis=1)))
    return numero,confianza



RECONOCEDOR=Reconocedor()

def verificar_trazos(raw):
    # Validamos coordenadas transitorias. No se incorporan al historial ni al JSON.
    if not isinstance(raw,list) or len(raw)>200: raise ValueError('Demasiados trazos; limpia el tablero.')
    trazos=[]; total=0
    for t in raw:
        if not isinstance(t,list): raise ValueError('Trazo inválido.')
        puntos=[]
        for p in t:
            if not isinstance(p,list) or len(p)!=2: raise ValueError('Punto inválido.')
            x,y=map(int,p)
            if not (0<=x<ANCHO and 0<=y<ALTO): raise ValueError('Punto fuera del tablero.')
            puntos.append((x,y)); total+=1
            if total>6000: raise ValueError('Dibujo demasiado largo; limpia el tablero.')
        if puntos: trazos.append(puntos)
    return trazos,total

def accion(s,p):
    tipo=p.get('tipo'); ack=int(p.get('ack',0))
    if ack<=s['ack']: return s
    s['ack']=ack
    if tipo=='nuevo':
        guardar(s); nuevo=nueva_sesion(); nuevo['ack']=ack; return nuevo
    if tipo in ('siguiente','repetir'):
        if not s['revelada']: s['mensaje']='Comprueba primero tu respuesta.'; return s
        if tipo=='siguiente': s['indice']+=1; s['intento']=1
        else: s['intento']+=1
        s.update(revelada=False, inicio=time.monotonic(), mensaje='Dibuja o escribe la respuesta.', modo=0)
        if s['indice']>=len(OPERACIONES): s['mensaje']='Terminaste los cuatro niveles.'
        return s
    if tipo in ('si','practica') and s['revelada'] and s['modo']==1:
        s['historial'][-1]['acierto']=int(tipo=='si')
        s['mensaje']='Evaluación corregida. Puedes continuar o practicar otra vez.'
        return s
    if tipo!='comprobar' or s['revelada'] or s['indice']>=len(OPERACIONES): return s
    nivel,a,b,esperada=OPERACIONES[s['indice']]
    teclado=p.get('modo')=='teclado'; total=0; trazos=[]
    if teclado:
        texto=str(p.get('respuesta','')).strip()
        if not texto.isdecimal() or len(texto)>4: s['mensaje']='Escribe un número entero.'; return s
        numero=int(texto); confianza=1.0
    else:
        trazos,total=verificar_trazos(p.get('trazos',[]))
        if total<MIN_PUNTOS: s['mensaje']='Dibuja la respuesta antes de comprobar.'; return s
        numero,confianza=reconocer_dibujo(trazos,RECONOCEDOR)
    seguro=numero is not None and confianza>=CONFIANZA_NUMERO
    acierto=int(numero==esperada) if seguro else -1
    s['modo']=2 if teclado else 1; s['revelada']=True
    s['historial'].append(dict(operacion=s['indice']+1,nivel=nivel,intento=s['intento'],esperada=esperada,
        respuesta=numero if numero is not None else -1,confianza=round(float(confianza),3),modo=s['modo'],acierto=acierto,
        segundos=round(max(0,time.monotonic()-s['inicio']),2),trazos=len(trazos),puntos=total))
    solucion=f'{a} {NIVELES[nivel][1]} {b} = {esperada}'
    lectura=f'Leí: {numero}. ' if seguro else 'No pude leer con seguridad. '
    s['mensaje']=('Muy bien. ' if acierto==1 else 'Sigue practicando. ' if acierto==0 else '')+('' if teclado else lectura)+'Solución: '+solucion
    return s


def panel(s):
    # Este HTML solo cambia al comprobar, corregir o avanzar, nunca por fotograma.
    i=s['indice']; terminado=i>=len(OPERACIONES)
    if terminado: titulo='Partida terminada'; sub='20 de 20 operaciones'
    else:
        n,a,b,_=OPERACIONES[i]; titulo=f'{a} {NIVELES[n][1]} {b} = ?'; sub=f'Nivel {n}: {NIVELES[n][0]} | Operación {i+1} de 20'
    return (f'<section id="dibuja-respuesta" data-ack="{s["ack"]}" data-indice="{i}" data-intento="{s["intento"]}" '
            f'data-revelada="{int(s["revelada"])}" data-modo="{s["modo"]}" style="text-align:center;padding:12px">'
            f'<div>{html.escape(sub)}</div><h1 style="font-size:40px;margin:5px">{html.escape(titulo)}</h1>'
            f'<div style="font-size:17px">{html.escape(s["mensaje"])}</div></section>')

HTML = '''<div class="juego-ligero">
<div class="dos">
 <section><h3>Cámara</h3><video id="video" autoplay playsinline muted></video>
 <div class="botones"><button id="cam">Activar cámara</button><button id="cal">Recalibrar</button></div>
 <p id="estado" role="status">Cámara apagada. También puedes usar el teclado.</p>
 <p>Índice: dibuja. Índice y medio: levanta el lápiz. Pinza pulgar-índice: comprueba.</p></section>
 <section><h3>Tablero</h3><div class="lienzo"><canvas id="tablero" width="640" height="400"></canvas><span id="cursor" hidden></span></div>
 <div class="botones"><button id="undo">Deshacer</button><button id="clear">Limpiar</button><button id="manual">Lápiz manual: no</button></div>
 <p>Separa los dígitos. También puedes dibujar con el ratón.</p></section>
</div>
<div class="botones"><button id="check" class="principal">Comprobar dibujo</button><input id="numero" type="text" inputmode="numeric" placeholder="Escribe tu respuesta" aria-label="Respuesta con teclado"><button id="keyboard">Comprobar número</button></div>
<div id="corregir" class="botones" hidden><button id="si">Mi dibujo era correcto</button><button id="practica">Necesito practicar</button></div>
<div class="botones"><button id="repetir" disabled>Volver a intentar</button><button id="siguiente" disabled class="principal">Siguiente operación</button><button id="nuevo">Nueva partida</button></div>
<p id="red" role="status"></p></div>'''
CSS=''' .juego-ligero {max-width:950px;margin:auto;color:var(--body-text-color);font-size:15px} .dos{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.5fr);gap:18px} section{min-width:0} video{width:100%;aspect-ratio:4/3;object-fit:contain;background:#111827;transform:scaleX(-1);border-radius:8px} .lienzo{position:relative} canvas{width:100%;height:auto;display:block;background:#fff;border:1px solid #b7c4cd;border-radius:8px;touch-action:none} #cursor{position:absolute;width:13px;height:13px;border:2px solid #0f766e;border-radius:50%;transform:translate(-50%,-50%);pointer-events:none} .botones{display:flex;gap:8px;flex-wrap:wrap;margin:10px 0} button,input{border:1px solid #94a3b8;border-radius:7px;padding:10px;background:var(--background-fill-secondary);color:inherit;min-height:42px} button{cursor:pointer} button:disabled{opacity:.45;cursor:default} .principal{background:#0f766e;color:white} input{flex:1;min-width:120px} p{margin:8px 0} [hidden]{display:none!important} @media(max-width:650px){.dos{grid-template-columns:1fr} video{max-height:220px}}'''

JS = r'''
// El vídeo nunca se envía a Gradio. HandLandmarker se ejecuta en este navegador.
const $=id=>element.querySelector('#'+id);
const video=$('video'), canvas=$('tablero'), ctx=canvas.getContext('2d'), cursor=$('cursor');
const W=640,H=400, VENTANA=__VENTANA__, FPS=20, PINZA_MS=450, GRACIA=140;
const CDN='https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21';
const MODEL='https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
// Deque de tamaño fijo: entra por la derecha y sale por la izquierda.
class Deque {constructor(n){this.n=n;this.a=[]} push(p){this.a.push(p);if(this.a.length>this.n)this.a.shift()} clear(){this.a.length=0} mean(){return [0,1].map(k=>this.a.reduce((s,p)=>s+p[k],0)/this.a.length)}}
const recientes=new Deque(VENTANA), trazos=[]; // Lista de puntos y pila de trazos (LIFO).
let detector=null, stream=null, running=false, starting=false, runId=0, active=false, manual=false, mouse=false;
let muestras=[], umbral=null, soltar=null, pinza=false, desde=null, consumida=false, lastDraw=0,lastSeen=0,lastFrame=-1,lastTick=0;
let ack=0,pending=0,pendingAt=0,revelada=false,finished=false,operacion=-1,intento=-1,lastStatus='',lastDiag=0,fps=0;
ctx.strokeStyle='#087e80';ctx.fillStyle='#087e80';ctx.lineWidth=7;ctx.lineCap='round';ctx.lineJoin='round';
function estado(t){if(t!==lastStatus){$('estado').textContent=t;lastStatus=t}}
function stopStroke(){active=false;recientes.clear();lastDraw=0}
function clear(){stopStroke();trazos.length=0;ctx.clearRect(0,0,W,H);cursor.hidden=true}
function segment(a,b){ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.stroke();if(a[0]===b[0]&&a[1]===b[1]){ctx.beginPath();ctx.arc(a[0],a[1],3.5,0,Math.PI*2);ctx.fill()}}
function redraw(){ctx.clearRect(0,0,W,H);for(const t of trazos){if(t.length)segment(t[0],t[0]);for(let i=1;i<t.length;i++)segment(t[i-1],t[i])}}
function point(p){if(revelada||finished||pending)return;if(!active){if(trazos.length>=200)return;trazos.push([]);active=true}const t=trazos[trazos.length-1],prev=t[t.length-1];if(prev&&Math.hypot(p[0]-prev[0],p[1]-prev[1])<1.5)return;if(trazos.reduce((a,t)=>a+t.length,0)>=5500){estado('Tablero lleno. Comprueba o limpia.');return}t.push(p);segment(prev||p,p)}
function showCursor(p){cursor.hidden=false;cursor.style.left=(100*p[0]/W)+'%';cursor.style.top=(100*p[1]/H)+'%'}
function send(tipo,extra={}){if(pending)return;stopStroke();pending=++ack;pendingAt=performance.now();$('red').textContent='Comprobando con el servidor...';trigger('click',{payload:{tipo,ack,...extra}})}
function check(){if(!revelada&&!finished&&!pending){if(trazos.reduce((a,t)=>a+t.length,0)<4){$('red').textContent='Dibuja primero la respuesta.';return}send('comprobar',{modo:'dibujo',trazos:trazos.map(t=>t.slice())})}}
// El panel de respuesta es independiente; no se vuelve a crear el canvas.
function sync(){const root=element.getRootNode();const p=root.querySelector?.('#dibuja-respuesta')||document.querySelector('#dibuja-respuesta');if(!p)return;const serverAck=Number(p.dataset.ack);ack=Math.max(ack,serverAck);if(pending&&serverAck>=pending){pending=0;$('red').textContent=''}else if(pending&&performance.now()-pendingAt>15000){pending=0;$('red').textContent='La respuesta tardó demasiado. Revisa Colab y vuelve a intentar.'}const i=Number(p.dataset.indice), j=Number(p.dataset.intento);if(i!==operacion||j!==intento){clear();$('numero').value='';operacion=i;intento=j}revelada=p.dataset.revelada==='1';finished=i>=20;$('siguiente').disabled=!revelada;$('repetir').disabled=!revelada;$('corregir').hidden=!(revelada&&p.dataset.modo==='1');$('check').disabled=revelada||finished;$('keyboard').disabled=revelada||finished;}
const timer=setInterval(()=>{if(!element.isConnected){clearInterval(timer);stopCamera();return}sync()},120);
function dist(a,b){return Math.hypot((a.x-b.x)*video.videoWidth,(a.y-b.y)*video.videoHeight)}
function angle(a,b,c){const x=(a.x-b.x)*video.videoWidth,y=(a.y-b.y)*video.videoHeight,u=(c.x-b.x)*video.videoWidth,v=(c.y-b.y)*video.videoHeight;const d=Math.hypot(x,y)*Math.hypot(u,v);return d?Math.acos(Math.max(-1,Math.min(1,(x*u+y*v)/d)))*180/Math.PI:0}
function extended(l,a,b,c){return angle(l[a],l[b],l[c])>120&&dist(l[0],l[c])>dist(l[0],l[b])*1.08}
function recalibrate(){muestras=[];umbral=null;soltar=null;pinza=false;desde=null;consumida=false;stopStroke();estado('Abre la mano y separa el pulgar del índice.')}
function process(l,t){if(!l){cursor.hidden=true;if(t-lastSeen>GRACIA){stopStroke();desde=null;pinza=false;consumida=false;estado('Muestra la mano frente a la cámara.')}return}lastSeen=t;const palma=Math.max(dist(l[0],l[9]),dist(l[5],l[17]));if(palma<8){stopStroke();return}const ratio=dist(l[4],l[8])/palma;
 if(umbral===null){if(ratio>.50){muestras.push(ratio);if(muestras.length>=8){muestras.sort((a,b)=>a-b);umbral=Math.max(.18,Math.min(.38,muestras[4]*.33));soltar=umbral+.12;estado('Calibración lista. Extiende el índice para dibujar.')}}return}
 if(mouse){cursor.hidden=true;return} if(revelada||finished||pending){stopStroke();cursor.hidden=true;return}
 const p=[Math.round(Math.max(0,Math.min(W-1,(1-l[8].x)*(W-1)))),Math.round(Math.max(0,Math.min(H-1,l[8].y*(H-1))))];showCursor(p);
 // La pinza tiene histéresis y debe mantenerse; no deja líneas al comprobar.
 if(ratio<(pinza?soltar:umbral)){pinza=true;stopStroke();if(desde===null)desde=t;if(t-desde>=PINZA_MS&&!consumida){consumida=true;check()}estado('Pinza: comprobar');return}
 pinza=false;desde=null;consumida=false;
 const idx=extended(l,5,6,8), med=extended(l,9,10,12);
 if(manual||(idx&&!med)){lastDraw=t;recientes.push(p);point(recientes.mean().map(Math.round));estado('Dibujando | '+fps.toFixed(0)+' FPS');}
 else if(med||t-lastDraw>GRACIA){stopStroke();estado('Lápiz levantado | '+fps.toFixed(0)+' FPS')}
}
async function loadModel(){if(detector)return;const {FilesetResolver,HandLandmarker}=await import(CDN+'/vision_bundle.mjs');const vision=await FilesetResolver.forVisionTasks(CDN+'/wasm');const opts={baseOptions:{modelAssetPath:MODEL,delegate:'GPU'},runningMode:'VIDEO',numHands:1,minHandDetectionConfidence:.5,minHandPresenceConfidence:.5,minTrackingConfidence:.5};try{detector=await HandLandmarker.createFromOptions(vision,opts)}catch(e){console.warn('GPU no disponible; usando CPU',e);opts.baseOptions.delegate='CPU';detector=await HandLandmarker.createFromOptions(vision,opts)}}
async function startCamera(){if(running){stopCamera();return}if(starting)return;starting=true;$('cam').disabled=true;const id=++runId;try{estado('Cargando MediaPipe en el navegador...');await loadModel();if(id!==runId)return;estado('Solicitando acceso a la cámara...');stream=await navigator.mediaDevices.getUserMedia({audio:false,video:{width:{ideal:320},height:{ideal:240},frameRate:{ideal:24,max:30}}});if(id!==runId){stream.getTracks().forEach(t=>t.stop());return}video.srcObject=stream;await video.play();if(id!==runId)return;running=true;lastFrame=-1;lastTick=0;recalibrate();$('cam').textContent='Detener cámara';requestAnimationFrame(t=>loop(t,id))}catch(e){stopCamera();estado('Error: '+e.message+'. Puedes jugar con teclado o ratón.');console.error(e)}finally{starting=false;$('cam').disabled=false}}
function stopCamera(){runId++;running=false;if(stream)stream.getTracks().forEach(t=>t.stop());stream=null;video.srcObject=null;stopStroke();cursor.hidden=true;$('cam').textContent='Activar cámara';estado('Cámara apagada.')}
function loop(t,id){if(!running||id!==runId||!element.isConnected)return;try{if(video.readyState>=2&&video.currentTime!==lastFrame&&t-lastTick>=1000/FPS){fps=lastTick?(.8*fps+.2*1000/(t-lastTick)):FPS;lastTick=t;lastFrame=video.currentTime;const result=detector.detectForVideo(video,t);process(result.landmarks[0],t)}}catch(e){stopCamera();estado('Error de seguimiento: '+e.message);console.error(e);return}requestAnimationFrame(t=>loop(t,id))}
$('cam').onclick=startCamera;$('cal').onclick=recalibrate;
$('manual').onclick=()=>{manual=!manual;stopStroke();$('manual').textContent='Lápiz manual: '+(manual?'sí':'no')};
$('undo').onclick=()=>{if(!revelada&&!pending){stopStroke();trazos.pop();redraw()}};$('clear').onclick=()=>{if(!revelada&&!pending)clear()};
$('check').onclick=check;$('keyboard').onclick=()=>{if(!revelada&&!finished)send('comprobar',{modo:'teclado',respuesta:$('numero').value})};$('numero').onkeydown=e=>{if(e.key==='Enter')$('keyboard').click()};
for(const id of ['si','practica','repetir','siguiente','nuevo'])$(id).onclick=()=>{if(id==='nuevo'&&!pending){clear();$('numero').value=''}send(id)};
// Accesibilidad: el tablero también acepta ratón y pantalla táctil.
function mousePoint(e){const r=canvas.getBoundingClientRect();return [Math.max(0,Math.min(W-1,Math.round((e.clientX-r.left)/r.width*W))),Math.max(0,Math.min(H-1,Math.round((e.clientY-r.top)/r.height*H)))]}
canvas.onpointerdown=e=>{if(revelada||pending||finished)return;mouse=true;stopStroke();canvas.setPointerCapture(e.pointerId);point(mousePoint(e))};canvas.onpointermove=e=>{if(mouse)point(mousePoint(e))};canvas.onpointerup=canvas.onpointercancel=()=>{mouse=false;stopStroke()};window.addEventListener('pagehide',stopCamera,{once:true});sync();
'''.replace('__VENTANA__', str(VENTANA_SUAVIZADO))


def crear_app():
    def vista(s):
        df,resumen,ruta=guardar(s)
        return s,panel(s),df,resumen,ruta
    def evento(s, evt: gr.EventData):
        p=getattr(evt,'payload',{})
        try:
            if not isinstance(p,dict): raise ValueError('Solicitud inválida.')
            s=accion(s,p)
        except Exception as e:
            traceback.print_exc(); s['mensaje']='Error al comprobar: '+str(e)
        return vista(s)
    with gr.Blocks(title='Dibuja la operación', analytics_enabled=False) as demo:
        s=gr.State(nueva_sesion)
        gr.Markdown('# Dibuja la operación\nCuatro niveles, veinte operaciones. Practica sin castigos.')
        cabecera=gr.HTML(panel(nueva_sesion()))
        juego=gr.HTML(value='',html_template=HTML,css_template=CSS,js_on_load=JS,apply_default_css=False)
        with gr.Accordion('Métricas de aprendizaje',open=False):
            gr.Markdown('¿Qué nivel necesita más práctica? Compara el porcentaje de aciertos. -1 indica que todavía no hay una evaluación segura.')
            df=gr.Dataframe(headers=COLUMNAS,datatype=['number']*len(COLUMNAS),interactive=False)
            resumen=gr.Dataframe(headers=RESUMEN,datatype=['number']*len(RESUMEN),interactive=False)
            archivo=gr.File(label='Descargar métricas JSON',interactive=False)
        demo.load(vista,s,[s,cabecera,df,resumen,archivo],api_visibility='private')
        juego.click(evento,s,[s,cabecera,df,resumen,archivo],show_progress='hidden',api_visibility='private',concurrency_limit=4)
    return demo


def lanzar():
    print('Iniciando Gradio. MediaPipe se cargará al activar la cámara.',flush=True)
    return crear_app().queue().launch(share=not bool(os.getenv('SPACE_ID') or os.getenv('DIBUJA_LOCAL')),inline=False,show_error=True,debug=not bool(os.getenv('SPACE_ID')),ssr_mode=False)

if __name__=='__main__':
    lanzar()
