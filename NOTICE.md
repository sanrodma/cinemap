# Avisos de terceros / Third-party notices

**ES.** La licencia MIT de este repositorio ([`LICENSE`](LICENSE)) cubre **únicamente el código de CineMap**. **No** cubre los datos ni
los recursos de terceros, que no se incluyen ni se redistribuyen aquí; cada persona los obtiene de su fuente y acepta sus términos.

**EN.** The MIT license of this repository ([`LICENSE`](LICENSE)) covers **only the CineMap code**. It does **not** cover third-party data or
resources, which are neither included nor redistributed here; each user obtains them from their source and accepts their terms.

| Recurso / Resource | Fuente / Source | Términos / Terms |
|---|---|---|
| MovieLens 25M | GroupLens, University of Minnesota — <https://grouplens.org/datasets/movielens/25m/> | Descarga desde GroupLens; sin redistribución sin permiso aparte; sin uso comercial ni con ingresos sin permiso previo de un profesor del proyecto GroupLens Research; no sugerir el aval de la Universidad de Minnesota ni de GroupLens; cite F. M. Harper and J. A. Konstan (2015), *The MovieLens Datasets: History and Context*, ACM TiiS 5(4); y, por usar el genoma de etiquetas, J. Vig, S. Sen and J. Riedl (2012), *The Tag Genome*, ACM TiiS 2(3). / Download from GroupLens; no redistribution without separate permission; no commercial or revenue-bearing use without prior permission from a faculty member of the GroupLens Research Project; cite Harper & Konstan (2015) and, for the tag genome, Vig, Sen & Riedl (2012); do not imply endorsement by the University of Minnesota or GroupLens. |
| NRC VAD Lexicon v2.1 | Saif M. Mohammad, National Research Council Canada — <https://saifmohammad.com/WebPages/nrc-vad.html> | Uso no comercial (investigación y educación), sin redistribución, atribución obligatoria; uso comercial: contactar al autor. Cite S. M. Mohammad (2025), *NRC VAD Lexicon v2*, arXiv:2503.23547. Para las expresiones de varias palabras, cite también S. M. Mohammad (2025), *Breaking Bad: Norms for Valence, Arousal, and Dominance for over 10k English Multiword Expressions*, IJCNLP-AACL 2025, doi:10.18653/v1/2025.ijcnlp-long.107 (recomendado por el NRC). / For multiword expressions, also cite that paper (recommended by the NRC). / Non-commercial research and education only; no redistribution; attribution required. |

**Demo pública / Public demo.** La demo descarga ambos recursos al arrancar y guarda una copia de trabajo en el disco efímero de su propio
servidor para no volver a descargarlos; no los ofrece para descargar ni los muestra completos. *The demo downloads both resources at start-up and
keeps a working copy on its own server's ephemeral disk; it does not offer them for download or display them in full.*
Si tienes dudas de que ese uso encaje con los términos del NRC, escribe al autor del léxico. *If in doubt whether this use fits the NRC terms, ask the lexicon's author.*

**Sin derechos comerciales / No commercial rights.** La licencia MIT **no concede** ningún derecho de uso comercial sobre MovieLens ni sobre el léxico NRC VAD; esos usos requieren permiso de GroupLens y del NRC, respectivamente. *The MIT license grants **no** commercial-use rights over MovieLens or the NRC VAD lexicon; such use requires permission from GroupLens and the NRC, respectively.*

**Código de terceros / Third-party code.** Las funciones base del curso IDI2 (`c_ini`, `centroides`, `clase`, `fx`, `forward`, `backward`, `perceptron_mc`, `test_train`) provienen del material del curso, con modificaciones marcadas en el código; no hay otro código de terceros copiado (las bibliotecas se instalan por separado con sus propias licencias). *The IDI2 course base functions listed above come from course material, with modifications marked in the code; no other third-party code is copied (libraries are installed separately under their own licenses).*
