/* ============================================================================
 * ENTRENAR CON UN LIBRO, fuera del navegador.
 *
 * Lee un libro, entrena una red que predice la palabra siguiente y guarda sus
 * pesos en un archivo .js que la web carga ya listo. Solo hace falta para volver
 * a entrenar. Necesita Node (https://nodejs.org), sin instalar nada más:
 *
 *   curl -L https://www.gutenberg.org/cache/epub/2000/pg2000.txt -o quijote.txt
 *   node entrenar-libro.js quijote.txt cervantes-datos.js
 *
 * Opciones, con sus valores normales:
 *   --contexto=4 --ocultas=96 --vocabulario=3000 --repasos=8 --tasa=0.1
 * ============================================================================ */

const fs = require("fs");
const os = require("os");
const { Worker, isMainThread, parentPort, workerData } = require("worker_threads");
const { RedCapas, softmax } = require("./comun.js");
const { partir } = require("./palabras.js");

/* ============================================================================
 * 1. OPCIONES
 * ============================================================================ */

// opciones: lo que se puede cambiar desde la línea de comandos.
const opciones = {
  contexto: 4, ocultas: 96, vocabulario: 3000, repasos: 8, tasa: 0.1,
  // hilos: cuántos procesadores trabajan a la vez. Como mucho la mitad, para
  // que el ordenador siga respondiendo.
  hilos: Math.max(1, Math.min(8, Math.floor(os.cpus().length / 2)))
};

// RARA: número de la "palabra" que sustituye a todas las que no caben en el
// vocabulario. PUNTO: número del punto, que también rellena los huecos iniciales.
const RARA = 0, PUNTO = 1;

/* ============================================================================
 * 2. DEL LIBRO A LOS NÚMEROS
 * ============================================================================ */

/**
 * Deja solo la novela: quita la licencia del Proyecto Gutenberg, las tasas y
 * prólogos, y los rótulos "Capítulo IV.".
 *
 * @param {string} texto
 * @returns {string}
 */
function limpiar(texto) {
  const novela = texto.replace(/\r/g, "")
    .replace(/^[\s\S]*?\*\*\* START OF[^\n]*\n/, "")
    .replace(/\*\*\* END OF[\s\S]*$/, "");
  // partes: lo que hay desde cada "Capítulo primero" hasta "Finis" o el final.
  const partes = novela.match(/^Capítulo primero\.[\s\S]*?(?=^Finis$|(?![\s\S]))/gim);
  return (partes || [novela]).join("\n").replace(/^Capítulo [^.\n]+\. /gim, "");
}

/**
 * Elige las palabras más frecuentes del libro. Cada una se guarda como más
 * aparece escrita: "Sancho" con mayúscula, "caballero" sin ella.
 *
 * @param {string[]} palabras
 * @returns {{vocabulario: string[], numeroDe: Map<string, number>}}
 */
function crearVocabulario(palabras) {
  // formas: por cada palabra en minúsculas, cuántas veces sale escrita de cada modo.
  const formas = new Map();
  palabras.forEach((palabra, i) => {
    const k = palabra.toLowerCase();
    if (!formas.has(k)) formas.set(k, { veces: 0, modos: {} });
    const forma = formas.get(k);
    forma.veces++;
    // Tras un signo, la mayúscula puede deberse al sitio: esa vez no cuenta.
    if (i > 0 && /\p{L}/u.test(palabras[i - 1])) forma.modos[palabra] = (forma.modos[palabra] || 0) + 1;
  });
  const elegidas = [...formas].filter(([k]) => k !== ".")
    .sort((a, b) => b[1].veces - a[1].veces).slice(0, opciones.vocabulario - 2);
  const vocabulario = ["(rara)", ".", ...elegidas.map(([k, { modos }]) =>
    Object.keys(modos).sort((a, b) => modos[b] - modos[a])[0] || k)];
  const numeroDe = new Map(vocabulario.map((palabra, n) => [palabra.toLowerCase(), n]));
  return { vocabulario, numeroDe };
}

/* ============================================================================
 * 3. ENTRENAMIENTO
 * ============================================================================ */

/**
 * Entradas encendidas para adivinar la palabra que ocupa una posición: una por
 * cada palabra anterior. Las demás, miles, valen 0 y ni se guardan ni se miran.
 *
 * @param {Int32Array} numeros El libro, palabra a palabra, como números.
 * @param {number} posicion
 * @returns {number[]} opciones.contexto posiciones de entrada.
 */
function encendidasEn(numeros, posicion) {
  return Array.from({ length: opciones.contexto }, (_, sitio) => {
    const donde = posicion - opciones.contexto + sitio;
    return (donde < 0 ? PUNTO : numeros[donde]) * opciones.contexto + sitio;
  });
}

/**
 * Crea la red con los pesos en una memoria que comparten todos los hilos.
 *
 * @param {number} cuantasPalabras Tamaño del vocabulario.
 * @param {SharedArrayBuffer|null} memoria null = crear una red nueva al azar;
 *   si no, la memoria de una red que ya existe.
 * @returns {{red: RedCapas, memoria: SharedArrayBuffer}}
 */
function redCompartida(cuantasPalabras, memoria = null) {
  const red = new RedCapas([cuantasPalabras * opciones.contexto, opciones.ocultas, cuantasPalabras]);
  const nueva = memoria === null;
  // Cada peso y cada sesgo ocupa 4 bytes.
  if (nueva) memoria = new SharedArrayBuffer(red.contarParametros() * 4);
  // Cada lista de la red pasa a ser una ventana a un tramo de esa memoria.
  let desde = 0;
  const mudar = lista => {
    const ventana = new Float32Array(memoria, desde * 4, lista.length);
    if (nueva) ventana.set(lista);
    desde += lista.length;
    return ventana;
  };
  red.pesos = red.pesos.map(filas => filas.map(mudar));
  red.sesgos = red.sesgos.map(mudar);
  return { red, memoria };
}

/**
 * Lo mismo que RedCapas.forward(), pero solo con las entradas encendidas.
 * Como valen 1, basta con sumar sus pesos.
 *
 * @param {RedCapas} red
 * @param {number[]} encendidas
 * @param {Float32Array} oculta Aquí se escriben las activaciones ocultas.
 * @param {Float32Array} probs Aquí se escribe la probabilidad de cada palabra.
 */
function predecir(red, encendidas, oculta, probs) {
  for (let j = 0; j < oculta.length; j++) {
    const pesos = red.pesos[0][j];
    let suma = red.sesgos[0][j];
    for (let k = 0; k < encendidas.length; k++) suma += pesos[encendidas[k]];
    oculta[j] = 1 / (1 + Math.exp(-suma));
  }
  // De aquí al final: sumas de la capa de salida y softmax.
  let max = -Infinity, total = 0;
  for (let s = 0; s < probs.length; s++) {
    const pesos = red.pesos[1][s];
    // Se suma de cuatro en cuatro: el resultado es el mismo y tarda la mitad.
    let a = red.sesgos[1][s], b = 0, c = 0, d = 0;
    for (let j = 0; j < oculta.length; j += 4) {
      a += oculta[j] * pesos[j];
      b += oculta[j + 1] * pesos[j + 1];
      c += oculta[j + 2] * pesos[j + 2];
      d += oculta[j + 3] * pesos[j + 3];
    }
    const suma = a + b + c + d;
    probs[s] = suma;
    if (suma > max) max = suma;
  }
  for (let s = 0; s < probs.length; s++) total += probs[s] = Math.exp(probs[s] - max);
  for (let s = 0; s < probs.length; s++) probs[s] /= total;
}

// MINIMO: por debajo de este error, una palabra se corrige solo de vez en cuando.
const MINIMO = 0.001;

/**
 * Lo mismo que RedCapas.train(), con dos atajos. Uno: solo se tocan las entradas
 * encendidas. Dos: casi todas las palabras tienen un error minúsculo; en vez de
 * dar siempre un paso de 0,0001, se da uno de 0,001 una de cada diez veces.
 * De media es lo mismo y ahorra casi todo el trabajo.
 *
 * @param {RedCapas} red
 * @param {number[]} encendidas
 * @param {number} correcta Número de la palabra que venía de verdad en el libro.
 * @param {Float32Array} oculta Espacio de trabajo.
 * @param {Float32Array} probs Espacio de trabajo.
 */
function aprender(red, encendidas, correcta, oculta, probs) {
  predecir(red, encendidas, oculta, probs);
  // culpa: parte del error que corresponde a cada neurona oculta.
  const culpa = new Float64Array(oculta.length);
  for (let s = 0; s < probs.length; s++) {
    let error = (s === correcta ? 1 : 0) - probs[s];
    if (s !== correcta && probs[s] < MINIMO) {
      if (Math.random() * MINIMO > probs[s]) continue;
      error = -MINIMO;
    }
    const paso = red.tasa * error;
    const pesos = red.pesos[1][s];
    for (let j = 0; j < oculta.length; j++) {
      culpa[j] += error * pesos[j];
      pesos[j] += paso * oculta[j];
    }
    red.sesgos[1][s] += paso;
  }
  for (let j = 0; j < oculta.length; j++) {
    const paso = red.tasa * culpa[j] * oculta[j] * (1 - oculta[j]);
    for (let k = 0; k < encendidas.length; k++) red.pesos[0][j][encendidas[k]] += paso;
    red.sesgos[0][j] += paso;
  }
}

/**
 * Trabajo de cada hilo: espera encargos y los cumple sobre la red compartida.
 * Un encargo es un tramo de posiciones del libro, para estudiarlas o para
 * examinarse de ellas. Los hilos no se esperan: a veces dos corrigen el mismo
 * peso a la vez y se pierde una corrección, pero son tan pocas que no importa.
 */
function trabajar() {
  Object.assign(opciones, workerData.opciones);
  const { numeros, cuantasPalabras, memoria } = workerData;
  const { red } = redCompartida(cuantasPalabras, memoria);
  const oculta = new Float32Array(opciones.ocultas), probs = new Float32Array(cuantasPalabras);

  parentPort.on("message", ({ examen, posiciones, avance }) => {
    // cuenta: aciertos a la primera, entre cinco, sorpresa acumulada y total.
    const cuenta = { primera: 0, cinco: 0, sorpresa: 0, total: 0 };
    posiciones.forEach((p, n) => {
      if (!examen) {
        // La tasa baja poco a poco: primero pasos largos y al final, retoques.
        red.tasa = opciones.tasa * (1 - 0.95 * (avance + n / posiciones.length / opciones.repasos));
        aprender(red, encendidasEn(numeros, p), numeros[p], oculta, probs);
        return;
      }
      predecir(red, encendidasEn(numeros, p), oculta, probs);
      const suya = probs[numeros[p]];
      // mejores: cuántas palabras tienen más probabilidad que la correcta.
      let mejores = 0;
      for (let s = 0; s < probs.length; s++) if (probs[s] > suya) mejores++;
      if (mejores === 0) cuenta.primera++;
      if (mejores < 5) cuenta.cinco++;
      cuenta.sorpresa -= Math.log(suya + 1e-12);
      cuenta.total++;
    });
    parentPort.postMessage(cuenta);
  });
}

/**
 * Reparte unas posiciones del libro entre los hilos y espera a que acaben.
 *
 * @param {Worker[]} hilos
 * @param {Int32Array} posiciones
 * @param {object} encargo examen = medir sin aprender; avance = parte del
 *   entrenamiento ya hecha, de 0 a 1.
 * @returns {Promise<{primera: number, cinco: number, dudas: number}>} Porcentaje
 *   de aciertos a la primera, porcentaje entre las cinco más probables, y entre
 *   cuántas palabras duda de media (perplejidad).
 */
async function repartir(hilos, posiciones, encargo) {
  const cuentas = await Promise.all(hilos.map((hilo, h) => new Promise(listo => {
    hilo.once("message", listo);
    hilo.postMessage({ ...encargo, posiciones: posiciones.filter((_, n) => n % hilos.length === h) });
  })));
  const suma = campo => cuentas.reduce((t, c) => t + c[campo], 0);
  return {
    primera: 100 * suma("primera") / suma("total"), cinco: 100 * suma("cinco") / suma("total"),
    dudas: Math.exp(suma("sorpresa") / suma("total"))
  };
}

/* ============================================================================
 * 4. GUARDAR LOS PESOS
 * ============================================================================ */

/**
 * Redondea los pesos de cada neurona para que quepan en un byte (-127 a 127).
 * Se pierde muy poca precisión y el archivo ocupa la cuarta parte.
 *
 * @param {Float32Array[]} filas Pesos de una capa, una lista por neurona.
 * @returns {{escalas: string, pesos: string}} En base64. Cada peso original es,
 *   más o menos, su byte por la escala de su neurona.
 */
function comprimir(filas) {
  const escalas = Float32Array.from(filas, fila => fila.reduce((m, p) => Math.max(m, Math.abs(p)), 1e-9) / 127);
  const bytes = Int8Array.from(filas.flatMap((fila, j) => Array.from(fila, p => Math.round(p / escalas[j]))));
  const base64 = lista => Buffer.from(lista.buffer).toString("base64");
  return { escalas: base64(escalas), pesos: base64(bytes) };
}

/* ============================================================================
 * 5. PROGRAMA
 * ============================================================================ */

/**
 * Programa principal: lee el libro, entrena la red y guarda los pesos.
 */
async function principal() {
  // archivos: el libro que se lee y el archivo que se escribe.
  const archivos = [];
  for (const argumento of process.argv.slice(2)) {
    const [, nombre, valor] = argumento.match(/^--(\w+)=([\d.]+)$/) || [];
    if (nombre in opciones) opciones[nombre] = Number(valor);
    else archivos.push(argumento);
  }
  const [libro, destino] = archivos;
  if (!destino || opciones.ocultas % 4 !== 0) {
    console.error("Uso: node entrenar-libro.js libro.txt destino.js [--ocultas=96 ...]\n" +
      "Las neuronas ocultas tienen que ser múltiplo de 4.");
    process.exit(1);
  }

  const palabras = partir(limpiar(fs.readFileSync(libro, "utf8")));
  const { vocabulario, numeroDe } = crearVocabulario(palabras);
  // numeros: el libro entero, con cada palabra cambiada por su número.
  const numeros = Int32Array.from(palabras, p => numeroDe.get(p.toLowerCase()) ?? RARA);

  // Un trozo de cada diez se aparta y no se estudia nunca: sirve de examen.
  // Tampoco se pregunta por las palabras raras: así la red nunca propone "(rara)".
  const TROZO = 1000;
  const posiciones = numeros.map((_, p) => p).filter(p => numeros[p] !== RARA);
  const esExamen = p => Math.floor(p / TROZO) % 10 === 9;
  const estudio = posiciones.filter(p => !esExamen(p)), examen = posiciones.filter(esExamen);

  const { red, memoria } = redCompartida(vocabulario.length);
  console.log(`${palabras.length} palabras y signos, ${new Set(palabras.map(p => p.toLowerCase())).size} distintos.`);
  console.log(`Vocabulario: ${vocabulario.length}. Queda fuera el ${(100 * (1 - posiciones.length / numeros.length)).toFixed(1)} % del texto.`);
  console.log(`Estudia ${estudio.length} y se examina de ${examen.length}. Pesos y sesgos: ${red.contarParametros()}.`);

  const hilos = Array.from({ length: opciones.hilos }, () => new Worker(__filename, {
    workerData: { opciones, numeros, cuantasPalabras: vocabulario.length, memoria }
  }));
  // Si un hilo falla, se para todo: seguir daría una red a medio entrenar.
  hilos.forEach(hilo => hilo.on("error", error => { throw error; }));
  const empieza = Date.now();
  for (let repaso = 1; repaso <= opciones.repasos; repaso++) {
    // Se baraja el orden (Fisher-Yates) para que no dependa de por dónde va el libro.
    for (let i = estudio.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [estudio[i], estudio[j]] = [estudio[j], estudio[i]];
    }
    await repartir(hilos, estudio, { examen: false, avance: (repaso - 1) / opciones.repasos });
    const { primera, cinco, dudas } = await repartir(hilos, examen, { examen: true });
    console.log(`Repaso ${repaso}: acierta el ${primera.toFixed(1)} %, entre cinco el ${cinco.toFixed(1)} %, ` +
      `duda entre ${dudas.toFixed(0)}. ${Math.round((Date.now() - empieza) / 1000)} s`);
  }
  hilos.forEach(hilo => hilo.terminate());

  const datos = {
    contexto: opciones.contexto, ocultas: opciones.ocultas, vocabulario,
    capas: red.pesos.map((filas, c) => ({
      ...comprimir(filas), sesgos: Buffer.from(Float32Array.from(red.sesgos[c]).buffer).toString("base64")
    }))
  };
  fs.writeFileSync(destino, `// Archivo creado por entrenar-libro.js: no lo edites a mano.\n` +
    `// Es una red ya entrenada: sus palabras y sus pesos, con un byte por peso.\nconst DATOS_LIBRO = ${JSON.stringify(datos)};\n`);
  console.log(`Guardado en ${destino}: ${(fs.statSync(destino).size / 1e6).toFixed(1)} MB.`);
}

// El mismo archivo sirve de programa principal y de hilo de trabajo.
if (isMainThread) principal();
else trabajar();
