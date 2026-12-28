/* ============================================================================
 * PIEZAS COMUNES de los ejemplos de texto, dibujos, fotos y generador.
 *
 *   1. RedCapas: la red neuronal, con las capas ocultas que se quieran.
 *   2. entrenar: repasa los ejemplos sin bloquear la página.
 *   3. Esquema: dibuja la red y explica qué neuronas deciden.
 *   4. Ayudas pequeñas de la interfaz.
 *
 * El ejemplo de los números (numeros.html) no usa este archivo: allí la red
 * está escrita con una sola capa oculta, que es más fácil de leer. Conviene
 * empezar por él.
 * ============================================================================ */

/* ============================================================================
 * 1. RED NEURONAL CON VARIAS CAPAS
 * ============================================================================ */

/**
 * Red neuronal de cualquier número de capas.
 *
 * Convención de nombres: c = capa de pesos, i = neurona de origen,
 * j = neurona de destino. pesos[c][j][i] une la neurona i de la capa c con la
 * neurona j de la capa c + 1. La capa 0 es la entrada.
 */
class RedCapas {
  /**
   * @param {number[]} tamanos Neuronas de cada capa: [entradas, ocultas..., salidas].
   * @param {object} opciones tasa = tasa de aprendizaje; salida = "softmax"
   *   (elegir una opción entre varias) o "sigmoide" (cada salida va por libre).
   */
  constructor(tamanos, { tasa = 0.1, salida = "softmax" } = {}) {
    this.tamanos = [...tamanos];
    this.tasa = tasa;
    this.salida = salida;
    this.pesos = [];
    this.sesgos = [];
    for (let c = 0; c < tamanos.length - 1; c++) {
      this.pesos.push(Array.from({ length: tamanos[c + 1] }, () => RedCapas.pesosAlAzar(tamanos[c])));
      this.sesgos.push(Array.from({ length: tamanos[c + 1] }, () => (Math.random() * 2 - 1) * 0.1));
    }
  }

  /**
   * Pesos iniciales de una neurona: números al azar entre -0.35 y 0.35.
   * @param {number} cuantos Un peso por cada valor que recibe la neurona.
   * @returns {Float32Array} Lista de números que el navegador recorre más rápido.
   */
  static pesosAlAzar(cuantos) {
    return Float32Array.from({ length: cuantos }, () => (Math.random() * 2 - 1) * 0.35);
  }

  /**
   * Cuántos números puede aprender la red: todos sus pesos y sesgos.
   * @returns {number}
   */
  contarParametros() {
    return this.tamanos.slice(1).reduce((total, n, c) => total + n * (this.tamanos[c] + 1), 0);
  }

  /**
   * Propagación hacia delante: cada capa mira las respuestas de la anterior.
   *
   * @param {number[]} entradas Valores de entrada.
   * @returns {number[][]} Activaciones de todas las capas; la última es la respuesta.
   */
  forward(entradas) {
    const capas = [entradas];
    for (let c = 0; c < this.pesos.length; c++) {
      const origen = capas[c];
      // activas: entradas distintas de 0. Las demás no suman nada y se saltan.
      const activas = [];
      for (let i = 0; i < origen.length; i++) if (origen[i] !== 0) activas.push(i);

      // sumas: sesgo + cada entrada por su peso, para cada neurona de esta capa.
      const sumas = new Array(this.tamanos[c + 1]);
      for (let j = 0; j < sumas.length; j++) {
        const pesosNeurona = this.pesos[c][j];
        let suma = this.sesgos[c][j];
        for (let k = 0; k < activas.length; k++) suma += origen[activas[k]] * pesosNeurona[activas[k]];
        sumas[j] = suma;
      }

      const esUltima = c === this.pesos.length - 1;
      capas.push(esUltima && this.salida === "softmax" ? softmax(sumas) : sumas.map(sigmoide));
    }
    return capas;
  }

  /**
   * Aprende de UN ejemplo: predice, mide el error y corrige todas las capas.
   *
   * @param {number[]} entradas Valores de entrada del ejemplo.
   * @param {number[]} objetivo Respuesta que debería dar la red.
   */
  train(entradas, objetivo) {
    const capas = this.forward(entradas);
    // errores: cuánto debe subir o bajar cada neurona de la capa que se corrige.
    // En la salida es la respuesta deseada menos la obtenida.
    let errores = capas[capas.length - 1].map((valor, j) => objetivo[j] - valor);

    // Se recorren las capas de la última a la primera: backpropagation.
    for (let c = this.pesos.length - 1; c >= 0; c--) {
      const origen = capas[c];
      const activas = [];
      for (let i = 0; i < origen.length; i++) if (origen[i] !== 0) activas.push(i);

      // anteriores: parte del error que corresponde a cada neurona de la capa de
      // antes. Se calcula con los pesos originales, antes de corregirlos.
      let anteriores = null;
      if (c > 0) {
        anteriores = new Array(origen.length).fill(0);
        for (let j = 0; j < errores.length; j++) {
          const error = errores[j];
          const pesosNeurona = this.pesos[c][j];
          for (let i = 0; i < anteriores.length; i++) anteriores[i] += error * pesosNeurona[i];
        }
        // origen × (1 - origen) es la pendiente de la sigmoide.
        for (let i = 0; i < origen.length; i++) anteriores[i] *= origen[i] * (1 - origen[i]);
      }

      // Corrección = tasa de aprendizaje × error × activación de origen.
      for (let j = 0; j < errores.length; j++) {
        const paso = this.tasa * errores[j];
        const pesosNeurona = this.pesos[c][j];
        for (let k = 0; k < activas.length; k++) pesosNeurona[activas[k]] += paso * origen[activas[k]];
        this.sesgos[c][j] += paso;
      }
      errores = anteriores;
    }
  }
}

/**
 * Comprime cualquier número al rango 0..1.
 * @param {number} x
 * @returns {number}
 */
function sigmoide(x) {
  return 1 / (1 + Math.exp(-x));
}

/**
 * Convierte puntuaciones en probabilidades que suman 1.
 * @param {number[]} puntos
 * @returns {number[]}
 */
function softmax(puntos) {
  // max: se resta para que la exponencial no desborde.
  const max = Math.max(...puntos);
  const exps = puntos.map(p => Math.exp(p - max));
  const total = exps.reduce((a, b) => a + b, 0);
  return exps.map(e => e / total);
}

/**
 * Respuesta ideal: todo ceros salvo un 1 en la posición correcta.
 * @param {number} posicion
 * @param {number} cuantos
 * @returns {number[]}
 */
function unoEn(posicion, cuantos) {
  const lista = new Array(cuantos).fill(0);
  lista[posicion] = 1;
  return lista;
}

/* ============================================================================
 * 2. ENTRENAMIENTO
 * ============================================================================ */

/**
 * Repasa todos los ejemplos varias veces. Cede el control al navegador cada
 * pocas centésimas de segundo, para que la página no se quede bloqueada.
 *
 * @param {RedCapas} red
 * @param {{entradas: number[], objetivo: number[]}[]} ejemplos
 * @param {number} epocas Repasos completos.
 * @param {function(number)} alAvanzar Recibe cada poco la época en curso.
 */
async function entrenar(red, ejemplos, epocas, alAvanzar = () => {}) {
  // ultimaPausa: última vez que se cedió el control. ultimoAviso: última vez que
  // se avisó a la página; repintarla a cada pausa frenaría el entrenamiento.
  let ultimaPausa = performance.now(), ultimoAviso = 0;
  for (let e = 1; e <= epocas; e++) {
    // Se barajan los ejemplos para que la red no dependa de su orden.
    const barajados = [...ejemplos].sort(() => Math.random() - 0.5);
    for (const { entradas, objetivo } of barajados) {
      red.train(entradas, objetivo);
      if (performance.now() - ultimaPausa > 40) {
        if (performance.now() - ultimoAviso > 300) {
          alAvanzar(e);
          ultimoAviso = performance.now();
        }
        await new Promise(seguir => setTimeout(seguir, 0));
        ultimaPausa = performance.now();
      }
    }
  }
}

/* ============================================================================
 * 3. ESQUEMA DE LA RED
 * ============================================================================ */

// Colores "R, G, B" de lo que suma (azul) y lo que resta (rojo).
const COLOR_SUMA = "56, 189, 248";
const COLOR_RESTA = "248, 113, 113";

/**
 * Dibuja la red en un canvas y escribe debajo qué neuronas influyen más.
 * El grosor de cada línea es la APORTACIÓN: activación de origen × peso.
 */
class Esquema {
  /**
   * @param {object} o Opciones:
   *   canvas, resumen: elementos de la página donde se dibuja y se escribe.
   *   red: función que devuelve la red actual (puede cambiar al reiniciar).
   *   entrada: { titulo, pintar(ctx, x, y, lado) } si la entrada es una imagen,
   *     o { titulo, lista() } si son valores con nombre: [{ i, nombre }].
   *   salida: { titulo, lista(valores) } con las salidas que se muestran, o
   *     { titulo, pintar(ctx, x, y, lado) } si la salida es una imagen.
   *   nombreSalida: función que da nombre a una salida.
   *   alElegir: se llama al tocar una neurona oculta, con (capa, índice).
   *   vacio: texto que se muestra mientras no hay nada que explicar.
   */
  constructor(o) {
    Object.assign(this, o);
    this.ctx = this.canvas.getContext("2d");
    // capas: activaciones de la última predicción; null si no hay ninguna.
    this.capas = null;
    // foco: neurona cuyas líneas se destacan, { capa, i }. null = la salida ganadora.
    this.foco = null;
    // elegida: neurona oculta cuyo filtro se muestra a la derecha.
    this.elegida = { capa: 1, i: 0 };
    this.canvas.addEventListener("click", e => this.alPulsar(e));
    new ResizeObserver(() => this.dibujar()).observe(this.canvas);
  }

  /**
   * Guarda una predicción nueva y redibuja.
   * @param {number[][]|null} capas Lo que devuelve RedCapas.forward().
   */
  mostrar(capas) {
    this.capas = capas;
    this.dibujar();
  }

  /**
   * Elige una neurona oculta: destaca sus líneas y avisa a la página.
   * @param {number} capa
   * @param {number} i
   */
  elegir(capa, i) {
    this.elegida = { capa, i };
    this.foco = { capa, i };
    this.alElegir(capa, i);
    this.dibujar();
  }

  /**
   * Nombre legible de una neurona, para el resumen.
   * @param {number} capa
   * @param {number} i
   * @returns {string}
   */
  nombre(capa, i) {
    if (capa === this.red().tamanos.length - 1) return this.nombreSalida(i);
    return this.red().tamanos.length > 3 ? `Capa ${capa} #${i}` : `Oculta #${i}`;
  }

  /**
   * Calcula dónde va cada elemento. Lo usan el dibujo y la detección de clics.
   * @returns {object}
   */
  disposicion() {
    const w = this.canvas.clientWidth, h = this.canvas.clientHeight;
    const tamanos = this.red().tamanos;
    const ultima = tamanos.length - 1;
    const estrecho = w < 520;
    const arriba = 42, util = h - arriba - 14;

    // Entrada: un recuadro con la imagen o una columna de valores con nombre.
    const lado = estrecho ? 64 : 120;
    const cajaE = { x: estrecho ? 6 : 18, y: arriba + (util - lado) / 2, lado };
    const listaE = this.entrada.lista ? this.entrada.lista() : [];
    const entradas = listaE.map((d, k) => ({
      ...d, x: cajaE.x + lado, y: arriba + ((k + 0.5) / listaE.length) * util
    }));

    // Salida: columna de opciones con su barra, o una imagen.
    const ladoS = estrecho ? 84 : 170;
    const xS = w - (this.salida.pintar ? ladoS + 10 : estrecho ? 128 : 230);
    const cajaS = { x: xS, y: arriba + (util - ladoS) / 2, lado: ladoS };
    const listaS = this.salida.lista ? this.salida.lista(this.capas ? this.capas[ultima] : null) : [];
    const salidas = listaS.map((i, k) => ({ i, x: xS, y: arriba + ((k + 0.5) / listaS.length) * util }));

    // Capas ocultas: repartidas entre la entrada y la salida, en zigzag.
    const ocultas = [];
    const desde = cajaE.x + lado;
    for (let c = 1; c < ultima; c++) {
      const n = tamanos[c];
      const x = desde + (xS - desde) * (c / ultima) - (this.salida.pintar ? 0 : 8);
      // columnas: las capas grandes se parten para que quepan los círculos.
      const columnas = n > 32 ? 4 : 2;
      const filas = Math.ceil(n / columnas);
      const hueco = estrecho ? 15 : 24;
      ocultas[c] = Array.from({ length: n }, (_, i) => {
        const col = i % columnas;
        return {
          i, x: x + (col - (columnas - 1) / 2) * hueco,
          y: arriba + ((Math.floor(i / columnas) + (col % 2 ? 0.75 : 0.25)) / filas) * util
        };
      });
    }
    return { w, h, estrecho, ultima, cajaE, entradas, cajaS, salidas, ocultas };
  }

  /**
   * Posiciones de las neuronas visibles de una capa.
   * @param {object} d Lo que devuelve disposicion().
   * @param {number} capa
   * @returns {{i: number, x: number, y: number}[]}
   */
  puntos(d, capa) {
    if (capa === 0) return d.entradas;
    return capa === d.ultima ? d.salidas : d.ocultas[capa];
  }

  /**
   * Neurona destacada: la que ha tocado el usuario o, si no, la salida ganadora.
   * @param {object} d Lo que devuelve disposicion().
   * @returns {{capa: number, i: number}|null}
   */
  activo(d) {
    const f = this.foco;
    if (f && (f.capa < d.ultima || d.salidas.some(s => s.i === f.i))) return f;
    if (!this.capas || !d.salidas.length) return null;
    const v = this.capas[d.ultima];
    return { capa: d.ultima, i: d.salidas.reduce((a, b) => (v[b.i] > v[a.i] ? b : a)).i };
  }

  /** Dibuja el esquema completo y el resumen. */
  dibujar() {
    const d = this.disposicion();
    if (!d.w || !d.h) return;
    const { ctx } = this;
    // dpr: píxeles físicos por píxel CSS; evita que se vea borroso.
    const dpr = window.devicePixelRatio || 1;
    this.canvas.width = Math.round(d.w * dpr);
    this.canvas.height = Math.round(d.h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.textBaseline = "middle";
    const activo = this.activo(d);

    this.cabecera(d);
    this.conexiones(d, activo);

    if (this.entrada.pintar) {
      this.haz(d);
      this.entrada.pintar(ctx, d.cajaE.x, d.cajaE.y, d.cajaE.lado);
      this.marco(d.cajaE);
    }
    this.etiquetas(d);
    for (let c = 1; c < d.ultima; c++) this.neuronas(d, c);
    if (this.salida.pintar) {
      this.salida.pintar(ctx, d.cajaS.x, d.cajaS.y, d.cajaS.lado);
      this.marco(d.cajaS);
    } else {
      this.opciones(d, activo);
    }
    this.resumir(d, activo);
  }

  /** Franja superior con el nombre de cada columna. */
  cabecera(d) {
    const { ctx } = this;
    const tamanos = this.red().tamanos;
    ctx.fillStyle = "#162033";
    ctx.fillRect(0, 0, d.w, 30);
    ctx.fillStyle = "#cbd5e1";
    ctx.font = `600 ${d.estrecho ? 11 : 12}px system-ui, sans-serif`;
    ctx.textAlign = "center";
    // minimo: centro más a la izquierda con el que el rótulo aún cabe entero.
    const minimo = ctx.measureText(this.entrada.titulo).width / 2 + 4;
    ctx.fillText(this.entrada.titulo, Math.max(minimo, d.cajaE.x + d.cajaE.lado / 2), 15);
    for (let c = 1; c < d.ultima; c++) {
      const x = d.ocultas[c].reduce((s, p) => s + p.x, 0) / d.ocultas[c].length;
      const texto = d.ultima > 2 ? `Capa ${c}` : d.estrecho ? "Ocultas" : "Capa oculta";
      ctx.fillText(d.estrecho ? texto : `${texto} (${tamanos[c]})`, x, 15);
    }
    ctx.fillText(this.salida.titulo, (d.cajaS.x + d.w) / 2, 15);
  }

  /** Líneas entre capas. Las de la neurona destacada van encima y más vivas. */
  conexiones(d, activo) {
    if (!this.capas) return;
    const { ctx } = this;
    const red = this.red();
    const lineas = [];
    for (let c = 0; c < d.ultima; c++) {
      const origenes = this.puntos(d, c), destinos = this.puntos(d, c + 1);
      const tramo = [];
      for (const a of origenes) for (const b of destinos) {
        const valor = this.capas[c][a.i] * red.pesos[c][b.i][a.i];
        const viva = !!activo && ((activo.capa === c && activo.i === a.i) || (activo.capa === c + 1 && activo.i === b.i));
        tramo.push({ a, b, valor, viva });
      }
      // max: mayor aportación del tramo, para comparar grosores dentro de él.
      const max = Math.max(0.001, ...tramo.map(l => Math.abs(l.valor)));
      tramo.forEach(l => { l.s = Math.abs(l.valor) / max; });
      lineas.push(...tramo);
    }
    lineas.sort((p, q) => p.viva - q.viva || p.s - q.s);
    for (const { a, b, valor, viva, s } of lineas) {
      ctx.strokeStyle = `rgba(${valor >= 0 ? COLOR_SUMA : COLOR_RESTA}, ${viva ? 0.2 + 0.8 * s : 0.13 * s})`;
      ctx.lineWidth = viva ? 0.4 + 4.6 * s : 1;
      const medio = (a.x + b.x) / 2;
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.bezierCurveTo(medio, a.y, medio, b.y, b.x, b.y);
      ctx.stroke();
    }

    // Si la salida es una imagen, cada neurona de la última capa oculta pinta
    // todos los píxeles: se dibuja un hilo por neurona, más vivo si está activa.
    if (this.salida.pintar) {
      for (const p of d.ocultas[d.ultima - 1]) {
        const viva = this.foco && this.foco.capa === d.ultima - 1 && this.foco.i === p.i;
        ctx.strokeStyle = viva ? "#facc15" : `rgba(${COLOR_SUMA}, ${0.45 * this.capas[d.ultima - 1][p.i]})`;
        ctx.lineWidth = viva ? 2.5 : 1;
        ctx.beginPath();
        ctx.moveTo(p.x, p.y);
        ctx.lineTo(d.cajaS.x, d.cajaS.y + ((p.y - 42) / (d.h - 56)) * d.cajaS.lado);
        ctx.stroke();
      }
    }
  }

  /** Haz amarillo: recuerda que una neurona de la capa 1 mira la imagen entera. */
  haz(d) {
    if (this.elegida.capa !== 1) return;
    const { ctx } = this;
    const p = d.ocultas[1][this.elegida.i], x = d.cajaE.x + d.cajaE.lado;
    ctx.fillStyle = "rgba(250, 204, 21, 0.10)";
    ctx.beginPath();
    ctx.moveTo(x, d.cajaE.y);
    ctx.lineTo(p.x, p.y);
    ctx.lineTo(x, d.cajaE.y + d.cajaE.lado);
    ctx.fill();
  }

  /** Borde de una imagen de entrada o de salida. */
  marco(caja) {
    this.ctx.strokeStyle = "#475569";
    this.ctx.lineWidth = 1.5;
    this.ctx.strokeRect(caja.x, caja.y, caja.lado, caja.lado);
  }

  /** Entradas con nombre: una etiqueta por valor, apagada si vale 0. */
  etiquetas(d) {
    const { ctx } = this;
    // alto: cabe en su fila aunque haya muchas entradas.
    const alto = Math.min(34, ((d.h - 56) / Math.max(1, d.entradas.length)) * 0.8);
    ctx.font = `${Math.min(13, alto * 0.75)}px system-ui, sans-serif`;
    ctx.textAlign = "center";
    for (const { i, nombre, x, y } of d.entradas) {
      const valor = this.capas ? this.capas[0][i] : 0;
      ctx.fillStyle = valor ? "#334155" : "#162033";
      ctx.fillRect(x - d.cajaE.lado, y - alto / 2, d.cajaE.lado, alto);
      ctx.fillStyle = valor ? "#f8fafc" : "#64748b";
      ctx.fillText(nombre, x - d.cajaE.lado / 2, y + 1, d.cajaE.lado - 6);
    }
  }

  /** Neuronas de una capa oculta: más claras cuanto más activas. */
  neuronas(d, capa) {
    const { ctx } = this;
    for (const { i, x, y } of d.ocultas[capa]) {
      const act = this.capas ? this.capas[capa][i] : 0;
      const elegida = this.elegida.capa === capa && this.elegida.i === i;
      ctx.fillStyle = `rgb(${30 + act * 218}, ${41 + act * 209}, ${59 + act * 193})`;
      ctx.strokeStyle = elegida ? "#facc15" : "#64748b";
      ctx.lineWidth = elegida ? 3 : 1;
      ctx.beginPath();
      ctx.arc(x, y, d.estrecho ? 6 : 8, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
  }

  /** Salidas con nombre, barra y porcentaje. */
  opciones(d, activo) {
    const { ctx } = this;
    const valores = this.capas ? this.capas[d.ultima] : null;
    const max = valores ? Math.max(...valores) : -1;
    for (const { i, x, y } of d.salidas) {
      const p = valores ? valores[i] : 0;
      const gana = valores && p === max;
      const conFoco = activo && activo.capa === d.ultima && activo.i === i;
      ctx.fillStyle = gana ? "#16a34a" : "#1e293b";
      ctx.strokeStyle = conFoco ? "#f8fafc" : "#64748b";
      ctx.lineWidth = conFoco ? 2.5 : 1;
      ctx.beginPath();
      ctx.arc(x, y, 8, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.textAlign = "left";
      ctx.fillStyle = gana ? "#86efac" : "#f8fafc";
      ctx.font = `${gana ? "700 " : ""}13px system-ui, sans-serif`;
      ctx.fillText(this.nombreSalida(i), x + 14, y + 1, d.estrecho ? 66 : 84);
      // La barra solo cabe en pantallas anchas.
      if (!d.estrecho) {
        const barraX = x + 104, barraW = d.w - barraX - 46;
        ctx.fillStyle = "#1e293b";
        ctx.fillRect(barraX, y - 4, barraW, 8);
        ctx.fillStyle = gana ? "#22c55e" : "#38bdf8";
        ctx.fillRect(barraX, y - 4, barraW * p, 8);
      }
      ctx.textAlign = "right";
      ctx.fillStyle = gana ? "#86efac" : "#cbd5e1";
      ctx.fillText(`${Math.round(p * 100)}%`, d.w - 6, y + 1);
    }
  }

  /** Escribe bajo el esquema las tres aportaciones que más suman y más restan. */
  resumir(d, activo) {
    if (!this.capas || !activo) {
      this.resumen.innerHTML = `<div class="ex-none">${this.vacio}</div>`;
      return;
    }
    const red = this.red();
    const { capa, i } = activo;
    const esSalida = capa === d.ultima;
    // Si la salida es una imagen, no hay opciones a las que sumar puntos.
    if (capa === d.ultima - 1 && this.salida.pintar) {
      this.resumen.innerHTML = `<div class="ex-title">${this.nombre(capa, i)} · activación: ${Math.round(this.capas[capa][i] * 100)}%</div>
        <div class="ex-none">${this.salida.explicacion}</div>`;
      return;
    }
    // De una salida interesa quién la apoya; de una oculta, a quién apoya ella.
    const datos = (esSalida
      ? this.capas[capa - 1].map((act, k) => ({ nombre: this.nombre(capa - 1, k), valor: act * red.pesos[capa - 1][i][k] }))
      : red.pesos[capa].map((p, k) => ({ nombre: this.nombre(capa + 1, k), valor: this.capas[capa][i] * p[i] }))
    ).filter(x => Math.abs(x.valor) >= 0.05);
    const max = Math.max(0.05, ...datos.map(x => Math.abs(x.valor)));
    const columna = (titulo, color, signo) => {
      const filas = datos.filter(x => x.valor * signo > 0).sort((a, b) => (b.valor - a.valor) * signo).slice(0, 3)
        .map(({ nombre, valor }) => `<div class="ex-row"><span>${nombre}</span>
          <div style="color:rgb(${color})"><div class="ex-bar" style="width:${Math.abs(valor) / max * 100}%"></div></div>
          <span>${signo > 0 ? "+" : "−"}${Math.abs(valor).toFixed(1)}</span></div>`).join("");
      return `<div><div class="ex-head" style="color:rgb(${color})">${titulo}</div>${filas || '<div class="ex-none">Nada apreciable</div>'}</div>`;
    };
    const pct = Math.round(this.capas[capa][i] * 100);
    this.resumen.innerHTML = `<div class="ex-title">${this.nombre(capa, i)} · ${esSalida ? "probabilidad" : "activación"}: ${pct}%</div>
      <div class="ex-cols">${columna(esSalida ? "Más suman" : "Suma más a", COLOR_SUMA, 1)}${columna(esSalida ? "Más restan" : "Resta más a", COLOR_RESTA, -1)}</div>`;
  }

  /** Clic en el esquema: destaca lo pulsado; un segundo clic lo suelta. */
  alPulsar(e) {
    const r = this.canvas.getBoundingClientRect();
    const mx = e.clientX - r.left, my = e.clientY - r.top;
    const d = this.disposicion();
    let hallado = null;
    if (d.salidas.length && mx > d.cajaS.x - 14) {
      const s = d.salidas.reduce((a, b) => (Math.abs(my - b.y) < Math.abs(my - a.y) ? b : a));
      hallado = { capa: d.ultima, i: s.i };
    } else {
      // cerca: distancia a la neurona más próxima; más de 14 px no cuenta.
      let cerca = 14;
      for (let c = 1; c < d.ultima; c++) for (const p of d.ocultas[c]) {
        const dist = Math.hypot(mx - p.x, my - p.y);
        if (dist < cerca) { cerca = dist; hallado = { capa: c, i: p.i }; }
      }
    }
    if (!hallado) return;
    if (this.foco && this.foco.capa === hallado.capa && this.foco.i === hallado.i) this.foco = null;
    else if (hallado.capa < d.ultima) { this.elegir(hallado.capa, hallado.i); return; }
    else this.foco = hallado;
    this.dibujar();
  }
}

/* ============================================================================
 * 4. AYUDAS DE LA INTERFAZ
 * ============================================================================ */

/**
 * Atajo de document.getElementById.
 * @param {string} id
 * @returns {HTMLElement}
 */
const $ = id => document.getElementById(id);

/**
 * Pinta valores como imagen cuadrada: verde = positivo, magenta = negativo.
 *
 * @param {HTMLCanvasElement} lienzo
 * @param {number[]} valores Tantos como píxeles, fila a fila.
 */
function pintarConSigno(lienzo, valores) {
  const lado = Math.sqrt(valores.length);
  lienzo.width = lienzo.height = lado;
  const c = lienzo.getContext("2d");
  const img = c.createImageData(lado, lado);
  // max: el brillo es relativo al valor más grande.
  let max = 0.001;
  for (const v of valores) max = Math.max(max, Math.abs(v));
  valores.forEach((v, i) => {
    const a = Math.abs(v) / max;
    const [r, g, b] = v >= 0 ? [50, 220, 110] : [220, 60, 170];
    img.data.set([a * r, a * g, a * b, 255], i * 4);
  });
  c.putImageData(img, 0, 0);
}

/**
 * Pinta valores de 0 a 1 como imagen cuadrada en blanco y negro.
 *
 * @param {HTMLCanvasElement} lienzo
 * @param {number[]} valores
 */
function pintarGris(lienzo, valores) {
  const lado = Math.sqrt(valores.length);
  lienzo.width = lienzo.height = lado;
  const c = lienzo.getContext("2d");
  const img = c.createImageData(lado, lado);
  valores.forEach((v, i) => img.data.set([v * 255, v * 255, v * 255, 255], i * 4));
  c.putImageData(img, 0, 0);
}

/**
 * Pinta las barras de probabilidad.
 *
 * @param {HTMLElement} contenedor
 * @param {{nombre: string, p: number}[]} filas p = probabilidad de 0 a 1.
 * @param {function(number)|null} alPulsar Si se da, cada fila es un botón.
 */
function pintarBarras(contenedor, filas, alPulsar = null) {
  const max = Math.max(...filas.map(f => f.p));
  contenedor.replaceChildren(...filas.map((f, k) => {
    const fila = document.createElement(alPulsar ? "button" : "div");
    fila.className = "bar-row ancha";
    fila.innerHTML = `<span></span><div class="bar-bg"><div class="bar-fill${f.p === max && max > 0 ? " top" : ""}" style="width:${f.p * 100}%"></div></div><span>${Math.round(f.p * 100)}%</span>`;
    // textContent evita interpretar como HTML un texto del usuario.
    fila.firstChild.textContent = f.nombre;
    if (alPulsar) fila.onclick = () => alPulsar(k);
    return fila;
  }));
}

/**
 * Rellena la lista de neuronas ocultas y elige una al cambiarla.
 *
 * @param {HTMLSelectElement} lista
 * @param {Esquema} esquema
 */
function prepararSelector(lista, esquema) {
  const tamanos = esquema.red().tamanos;
  for (let c = 1; c < tamanos.length - 1; c++) for (let i = 0; i < tamanos[c]; i++) {
    const opcion = document.createElement("option");
    opcion.value = `${c}-${i}`;
    opcion.textContent = esquema.nombre(c, i);
    lista.appendChild(opcion);
  }
  lista.onchange = () => esquema.elegir(...lista.value.split("-").map(Number));
}

/**
 * Desactiva los botones mientras se entrena, para no mezclar dos entrenamientos.
 * @param {boolean} si
 */
function ocupado(si) {
  document.querySelectorAll("main button, main input, main textarea").forEach(b => { b.disabled = si; });
}

// Node (el programa entrenar-libro.js) necesita que se le diga qué puede usar.
// En el navegador, "module" no existe y esta línea no hace nada.
if (typeof module !== "undefined") module.exports = { RedCapas, softmax };
