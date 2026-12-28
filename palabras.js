/* ============================================================================
 * PALABRAS: cómo se parte un texto y cómo se vuelve a montar.
 *
 * Lo usan el programa que entrena (entrenar-libro.js) y la página que escribe
 * (cervantes.html). Tienen que hacerlo exactamente igual: si no, la red vería
 * en la web algo distinto de lo que estudió.
 * ============================================================================ */

// FINALES: signos que terminan una frase.
const FINALES = [".", "?", "!"];

/**
 * Parte un texto en palabras y signos de puntuación. Cada signo cuenta como una
 * palabra más, así la red aprende también dónde van las comas. Las rayas de
 * diálogo, las comillas y los números se descartan.
 *
 * @param {string} texto
 * @returns {string[]}
 */
function partir(texto) {
  return texto.normalize("NFC").match(/\p{L}+|[.,;:¿?¡!]/gu) || [];
}

/**
 * Forma simplificada de una palabra: en minúsculas y sin acentos. Sirve para
 * entender "corazon" aunque el libro diga "corazón". La ñ se respeta.
 *
 * @param {string} palabra
 * @returns {string}
 */
function sinAcentos(palabra) {
  return palabra.toLowerCase().normalize("NFD").replace(/[\u0300\u0301\u0308]/g, "").normalize("NFC");
}

/**
 * Añade una palabra o un signo a un texto, con los espacios y las mayúsculas
 * que le corresponden.
 *
 * @param {string} texto
 * @param {string} palabra
 * @returns {string}
 */
function pegar(texto, palabra) {
  const antes = texto.trimEnd();
  if (/^[.,;:?!]$/.test(palabra)) return antes + palabra;
  // empieza: la palabra va al principio de una frase.
  const empieza = antes === "" || /[.?!][¿¡]?$/.test(antes) || /^[¿¡]$/.test(antes);
  const escrita = empieza ? palabra[0].toUpperCase() + palabra.slice(1) : palabra;
  return antes + (antes === "" || /[¿¡]$/.test(antes) ? "" : " ") + escrita;
}

// Node necesita que se le diga qué puede usar; el navegador ignora esta línea.
if (typeof module !== "undefined") module.exports = { FINALES, partir, sinAcentos, pegar };
