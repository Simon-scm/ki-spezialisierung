# Forschungsrichtung
Wie kann ein hybrider Ansatz aus unüberwachter Anomalieerkennung und explizitem Accounting-Domänenwissen konzipiert werden, um statistisch auffällige von fachlich relevanten Kontierungskombinationen in Journal Lines zu unterscheiden?

Die Forschungslücke könnte der hybride Prozess sein in dem die Verfahren verwendet werden (ML -> Regeln -> 2x2 Matrix -> Materialität und Kontext für Priorisierung -> Experte -> knowledge growth) 



# Dinge die ich einbauen / ansprechen möchte

## Data
- Wo kommen die Daten her und welche Form haben sie?
- Was muss man beachten? -> Welche Feature sollte man auswählen um der Sache wirklich nachzukommen
- Wie sollte man mit Beträgen umgehen und warum?
- Wie geht man mit den kategorialen Daten um? (One hot encoding?, Embeddings? etc.)


## ML Verfahen / Stand der Forschung
- Welche Verfahren bieten sich mit Blick auf die Datenlage an und warum? (Wieso unüberwacht)
- Wie funktioniert Isolation Forrest, Autoencoder und k-Modes (Wei 2024) (Input, Output, grobe Funktionsweise) und Vor- und Nachteile -> Welches sollte man wann verweden (vielleicht auch ansemble learning?)
- Wie sollte Anomalie Arten gelayert werden um gute Ergebnisse zu erzielen (Global Anomaly + Local Anomaly)

## Forschungslücke
- Statistische Anomalie != fachliche Unplausibilität (Semantic Gap)
- Aber es gilt auch regel hit != fachliche Unplausibilität deswegen existieren hier viele FP
- 2x2 Matrix mit interessanten Bereichen (Discovery Zone und Hohe Prüfpriotität) -> FP reduzieren und trotzdem in der DZ (der einen Hälfte der Differenzmenge) neues entdecken können
- Was machen wir mit der anderen Hälfte der Differenzmenge? Hier könnten auch TP sein (weil ich glaube Gronewald 2024 hat gesagt die JETs erkennen alles aber halt mit vielen FP)?!
- Die Kombination in 3 sichtbarbleibenden Schritten (ML -> Regeln -> Experte) um Explainability aufrechtzuerhalten und knowledge growth zu enablen
- Wie definiert man die Regeln im hybriden Ansatz
- Prozessablauf für hybride Prüfung definierern (3 Ebenen: ML -> Rules -> Lokation in der 2x2 Matrix -> Prüfung durch Experte mit mehren Stammdaten, Kommentaren, Wert -> Klassifikation als zb. True Positive)




# Literaturrecherche mit Stellen-Klassifikation (zur argumentativen Herleitung und Rückhalt für den Aufbau der Arbeit)

------------------
## Datenstruktur, Datenaufbereitung, Feature Engineering und Herausforderungen

### Gronewald 2026 S.3 (Warum accounting data komplex ist)
"Consequently, accounting data is not only structurally rich but also subject to tight consistency and auditability constraints. In summary, the structural rigor imposed by double-entry bookkeeping, coupled with regulatory compliance requirements and mixed data types, renders accounting data a uniquely structured and semantically rich domain. These attributes present both opportunities and challenges for computational analysis and underscore the importance of domain-specific understanding when designing and evaluating algorithms for anomaly and fraud detection in accounting contexts."

### Gronewald 2026 S.6 ff (Wie Daten meistens vorliegen, was daraus für Probleme entestehen und wie man sie analysieren könnte)
"High data complexity: Real-world anomalies often emerge from interactions across multiple attributes and  hierarchical levels of abstraction. • Lack of labeled data: Especially in domains such as fraud detection, ground truth labels for anomalies are rare  or unavailable, which limits the use of supervised learning. • Ill-defined boundaries: The distinction between normal and abnormal is not always clear-cut; slight variations  may not constitute true anomalies but can be mistakenly flagged.   • Presence of noise: Random data noise may mimic the characteristics of anomalies, while genuine anomalies  may be masked by fluctuations in noisy data. • Adversarial behavior: In domains such as fraud detection, malicious actors may deliberately adapt their behavior  to avoid detection, necessitating dynamic and adaptive detection techniques.  To address these challenges, deep learning-based methods have increasingly gained attention in the last years. Techniques such as autoencoders, variational autoencoders, and graph neural networks have demonstrated the ability to learn abstract, non-linear representations of normal data behavior, against which deviations can be detected (Pang et al., 2021; Han et al., 2022). However, these methods are not without drawbacks: they often require large volumes of training data, are computationally intensive, and may suffer from low interpretability—factors that complicate their use in high-stakes environments such as auditing. Another major challenge lies in the limited transferability of anomaly detection approaches across domains."

### Gronewald 2026 S.6
"limited by restrictive modeling assumptions, sensitivity to feature representation, or difficulties in high-dimensional and complex data settings."

### Bakumenko 2022 S.10 (Feature Engineering in Bezug auf Information über Credit/Debit Buchung ohne Amount betrachten zu müssen)
"Feature engineering is a broad term that includes existing feature transformation and generation of new features. In this subsection, we will explain simpler transformations, while more complex data manipulations are covered in the following subsections. As previously discussed, in our dataset we dropped a monetary amount column AMOUNT. A debit-credit sign is an important feature to find bookkeeping anomalies. We derived a sign from the AMOUNT column values and concatenated _D (debit) or _C (credit) with the values from a categorical feature ACCOUNT. A new column that contains account number and debit-credit sign is called ACCOUNT_DC."
### Bakumenko 2022 S.9 (Hohe Feautre-Kardinalität und das Kombination die Patterns erzeugt)
"We can observe that there are 426 unique account numbers, which makes it a feature of high cardinality, while the rest of the high-cardinality attributes will be used to group transactions on journal entry level. As previously mentioned, a transaction on its own will not create booking patterns, but only transactions combination within a journal will. There are no records with missing values in the prepared data."

### Scheyer 2017 S.10
"to train autoencoder neural networks, we preprocessed the categorical journal entry attributes to obtain a binary (”one-hot” encoded) representation of each journal entry. This preprocessing resulted in a total of 401 encoded dimensions for dataset A and 576 encoded dimensions for dataset B."



-------------------
## Was sind Anomalien, welche Arten sind für die Projektarbeit relevant und wie können sie erkannt werden?

### Gronewald 2026 S.5
"anomalies can be defined as unusual or unexpected patterns in accounting data. From the auditor’s perspective, such anomalies are treated as audit leads that warrant closer examination."

### Gronewald 2026 S.6
"In computer science, it refers to the task of identifying data instances that significantly deviate from the norm. The concept is fundamentally datacentric: what constitutes an anomaly is determined by patterns and distributions within the data itself, while the semantic interpretation depends on the application domain. Traditionally, anomaly detection relied on rule-based and statistical techniques."

### Gronewald 2026 S.6 
"Multivariate anomalies, by contrast, arise from unusual relationships among attributes or, in dependent data, between linked cases, and therefore require joint analysis." S.6

### Bakumenko 2022 S.4
"Output from unsupervised models is based on the test data-related properties understanding and findings, and the main goal is to extract data structure instead of specific classes. This includes distance and density-based clustering as a method to group data instances into ones with similar properties....In anomaly detection process with unsupervised machine learning, there is no target attribute (label) that is considered during a model fitting process. It is expected that scanning through the whole dataset, an automatic learning process will differentiate data instances that deviate from normality perceived by the model. In a setting where there are no labels or there may exist unknown anomaly patterns, it may be highly beneficial [3]."

### Bakumenko 2022 S.4 (Globale und lokale Anomalien)
"Two types of the anomalies were established: global anomalies standing for having infrequently appearing feature values and local anomalies standing for an unusual combination of feature values."

### Schreyer 2017 S.3 (Globale und lokale Anomalie betrachten um Scoring zu bilden)
"In order to conduct fraud, perpetrators need to deviate from regular system usage or posting pattern. Such deviations are recorded by a very limited number of ”anomalous” journal entries and their respective attribute values. Based on this observation we propose a novel scoring methodology to detect anomalous journal entries in large scale accounting data. The scoring considers (1) the magnitude of a journal entry’s reconstruction error obtained by a trained deep autoencoder network and (2) regularizes it by the entry’s individual attribute probabilities. This anomaly assessment is highly adaptive to the often varying attribute value probability distributions of journal entries. Furthermore, it allows to flag entries as ”anomalous” if they exceed a predefined scoring threshold."

### Schreyer 2017 S.6 (Wie Autoencoder funktionieren)
"In general, autoencoder networks are comprised of two nonlinear mappings referred to as encoder fθ and decoder gθ network [40]. Most commonly the encoder and the decoder are of symmetrical architecture consisting of several layers of neurons each followed by a nonlinear function and shared parameters θ. The encoder mapping fθ(·) maps an input vector xi to a compressed representation zi in the latent space Z. This latent representation zi is then mapped back by the decoder gθ(·) to a reconstructed vector xˆi of the original input space......To prevent the autoencoder from learning the identity function the number of neurons of the networks hidden layers are reduced indicating Rdx > Rdz (usually referred to as ”bottleneck” architecture). Imposing such a constraint onto the network’s hidden layer forces the autoencoder to learn an optimal set of parameters θ∗ that result in a ”compressed” model of the most prevalent journal entry attribute value distributions and their dependencies."

### Schreyer 2017 S.8 (Value co-occurrence -> lokale Anomalie und wie sie mit autoencodern erkannt werden kann)
"Attribute value co-occurrence: To account for the observation of irregular attribute value co-occurrences and to target local anomalies, we determine a journal entry’s reconstruction error derived by training a deep autoencoder neural network. For example, the probability of observing a certain general ledger account in combination with a specific posting type within the population of all journal entries X. Anomalous co-occurrences are hardly learned by the network and can therefore not be effectively reconstructed from their low-dimensional latent representation. Therefore, such journal entries will result in a high reconstruction error."

### Schreyer 2017 S.8 (Scoring als kombination von globalen und lokalen Anomaliewerten)
"Accounting anomaly scoring: Observing both characteristics for a single journal entry, we can reasonably conclude (1) if an entry is anomalous and (2) if it was created by a ”regular” business activity. It also implies that we have seen enough evidence to support our judgment. To detect global and local accounting anomalies in real-world audit scenarios we propose to score each journal entry xi by its reconstruction error RE regularized by its normalized attribute probabilities AP given by:"

### Gronewald 2024 S.13 (Warum unsupervised learning)
"Given the fact that in real-world audit settings data is usually not labelled and that we are not aiming for a generally valid model with our approach, but rather training for each audit mandate, we decided to use exclusively unsupervised learning models."

### Gronewald 2024 S.13 (Wie Autoencoder funktionieren)
"Deep Autoencoders are a type of neural network architecture, which is designed to compress the journal entries into a lower dimensional latent representation and to reconstruct them from the latent representation back into the output layer. We chose a network architecture with one input layer, seven fully connected hidden layers and one output layer. The size of the input layer depends on the length of the feature vector."

### Gronewald 2024 S.14 (Wie Isolation Forrest funktioniert)
"Isolation Forest is a tree-based algorithm that recursively divides the data set into random partitions until each data point is isolated from the other data points. During this process, anomalies are isolated from the remaining data points faster than normal data points. Accordingly, the path length is documented during the division and converted into an anomaly score per data point."

### Wei 2024 S.13 (k-modes)
"The CBVL outliers are identified by K-Modes Clustering (Huang 1998), which is designed to cluster data with categorical variables only. The number of clusters, k, is a necessary parameter to execute the model. As a rule of thumb, an effective way to obtain the optimal k value is the elbow method. Initially, the model selects k frequent combinations to be the centers of k clusters (i.e., k modes). Subsequently, the distance between each observation and the center of each cluster is calculated with a dissimilarity measure3 to determine the nearest cluster that the observation belongs to. The k modes are updated until the within-cluster difference reaches the minimum. After ranking the k clusters according to their cluster sizes, observations in the smallest clusters carry infrequent combinations."


---------------------
## Wie bisher viel gearbeitet wurde

### Gronewald 2026 S.5
"These tests aim to identify postings that deviate from expectations based on prior knowledge or predefined rules. Examples of common JETs include: 
• Identifying entries made manually near the end of the reporting period, 
• Detecting entries with rounded or zero values, 
• Filtering for postings without associated documentation or approval, 
• Isolating entries involving unusual account combinations or rarely used G/L accounts.  
These procedures are predominantly rule- or statistical-based and reflect the auditor’s domain expertise and knowledge of control risks. However, they also face well-known limitations. Firstly, the distinction between expected and anomalous behavior in complex business environments is often ambiguous. This makes the definition of normality inherently difficult, often leading to a high number of false positives in JETs. Second, rule-based procedures such as JETs typically only recognize known patterns and are unable to detect novel or evolving forms of irregular behavior. This results in an unknown number of false negatives and, in a business context, the potential for economic damage."

### Schreyer 2017 S.1
"Nowadays, the majority of applied techniques refer to handcrafted rules derived from known fraud scenarios. While fairly successful, these rules exhibit the drawback that they often fail to generalize beyond known fraud scenarios and fraudsters gradually find ways to circumvent them."

### Schreyer 2017 S.2
"To detect potentially fraudulent activities international audit standards require the direct assessment of journal entries [2],[22]. Nowadays, the majority of applied techniques to examine journal entries refer to rules defined by experienced chartered accountants or fraud examiners that are handcrafted and often executed manually. The techniques, usually based on known fraud scenarios, are often referred to as ”red-flag” tests (e.g. postings late at night, multiple vendor bank account changes, backdated expense account adjustments) or statistical analyses (e.g. Benford’s Law [9], time series evaluation). Unfortunately, they often don’t generalize beyond historical fraud cases already known and therefore"

### Gronewald 2024 S.1
"Journal Entry Tests (JETs) are a mandatory part of annual audits to evaluate and assess both high risk audit areas and potential material misstatements. However, as JETs are designed to detect known patterns based on domain knowledge, the resulting lists are often very large and require substantial additional effort from the auditor. To ensure the economic efficiency of the audit, the number of false positives in JET result lists must be reduced."


----------------------
## Motivation für ML Verfahren und Forderung von hybriden Ansätzen aufgrund des Semantic Gaps

### Gronewald 2026 S.6  (ML kombiniert mit Domainenwissen)
"These limitations have prompted researchers and practitioners alike to explore data-driven approaches, particularly those from the field of ML, to improve anomaly detection in auditing. However, the use of these techniques must be grounded in a thorough understanding of the characteristics specific to the domain, as described in Section 2.1. Without this understanding, computational methods risk producing inaccurate results or overlooking contextually relevant signals. In summary, from an audit perspective, anomaly detection is a core activity that helps to identify material misstatements and improve the reliability of financial reporting. However, the complexity and volume of modern accounting data is increasingly challenging traditional methods. This provides strong motivation for integrating ML techniques into auditing."

### Gronewald 2026 S.7 (Hybrides Verfahren für erfolgreiches Anwenden - Überwindung des Semantic Gap)
"However, a successful application in auditing and accounting contexts requires a tight integration with domain knowledge, including the semantic interpretation of anomalies and the structured nature of accounting data. Bridging this gap between computational models and domain-specific requirements is a key research challenge"

### Gronewald 2026 S.25 (Sehr interassant für den Aufruf der 2x2 Matrix)
"A further research topic concerns the design of systems that can detect both known and unknown irregularities. The literature suggests that neither purely supervised nor purely unsupervised approaches are sufficient for all audit settings. Supervised learning is useful for recurring and previously formalized patterns, whereas unsupervised approaches are better suited for identifying novel deviations. Future research should therefore investigate hybrid architectures that combine supervised, unsupervised, and semi-supervised learning with explicit domain knowledge, such as business rules, control logic, impossible account combinations, or implausible posting patterns. Such systems appear particularly promising for audit contexts because they combine statistical flexibility with domain-specific constraints."

### Gronewald 2026 S.22 (Semantic Gap)
"When ML methods are applied, this creates a tension between statistical deviations and the semantics of the audit domain. From a domain perspective, the detection target is not an unusual data point, but rather a potentially relevant indicator of misstatements and the resulting error or fraud. As a result, audit-relevant misstatements are not detected directly, but rather through data-driven proxies of them. The quality of the approaches is therefore directly related to the adequacy of the modeling of the detection target. The link between these two points is the semantic gap."


### Gronewald 2026 S.22 (Aufruf zur Verbindung von ex ante und ex post)
"In the first case, the anomaly status depends on a retrospective interpretation by a subject matter expert; in the second case, it depends on prior formalization. As a result, the field lacks not only a stable definition of anomalies, but also a stable notion of what counts as a successful detection result. The resulting challenge is not primarily to improve anomaly detection models in a technical sense, but to establish a more stable semantic translation between data-centric deviation and audit-relevant irregularity."

### Bakumenko 2022 S.3
"Compared to rule-based anomaly detection which is limited to manually programmed algorithms, the ML approach benefits from automatic learning and the detection of hidden patterns based on the labeled data or deviations from normality across the whole dataset that best suit the purpose of adaptation to data and conceptual drifts."

### Schreyer 2017 S.13 (Gut um trotzdem nochmal die Problematik mit den False Positives herauszustellen und zu zeigen das FP verringert werden können)
"Increasing the number of hidden layers (in an Autoencoder) reduces the number of detected anomalies. While preserving recall of 100%, the deepest trained autoencoder architecture (AE 9) results in a low fraction of 0.16% detected anomalies in dataset A and 0.62% detected anomalies in dataset B. The observed results show that the autoencoder depth substantially affects its ability to model the inherent manifold structure within each dataset. Figure 6 (left) illustrates the anomaly score ASi distributions of the distinct journal entry classes using a trained deep autoencoder"

### Gronewald 2024 S.15 (Wichtig um mein Vorgehen von H1 und H2 zu differenzieren und zu erklären warum - 2x2 Matrix)
"While rule-based systems are effective at identifying known issues based on established rules, ML can uncover previously unknown patterns and correlations (Bhattacharyya et al., 2011; Gepp et al., 2018; Perols, 2011; Perols et al., 2016). Thus, using different anomaly detection approaches, we are convinced that a dual approach reduces the likelihood of FP and enhances the overall performance of the audit process. Our first hybrid approach (H1) deals with the independent application of JETs and ML-models. By intersection the result lists, we focus our analysis only on those postings, which are recognized by both approaches. H1 is based on the consideration that by intersecting the result lists, the FPs can be reduced. A different approach is followed in approach H2. Here, JETs are executed first. The results and information obtained are then considered as additional features in the data and used as additional features within model training."

### Gronewald 2024 S.2 (Aufruf hybride Verfahren)
"However, less attention is given to the combination of rulebased and ML-based methods so far. Subsequently, in this research in progress paper we investigate how a hybrid anomaly detection approach can address mentioned challenges and improve audit efficiency. Inspired by integrating 3 established rule-based methods and ML-based methods for anomaly detection, we research out the combination of both approaches to capitalize on their respective advantages."

### Wei 2024 S.4 (ML um records zu identifizieren die von den bekannten kritischen Mustern (Regeln) abweichen -> Gut für Herleitung der Discovery Zone)
"The effectiveness of full-population testing techniques significantly depends on auditors’ knowledge and expertise, which are essential for creating a detailed list of risk factors and assigning appropriate weights (i.e., weighted-risk-filter techniques). Although auditors’ judgment is often effective – for instance, auditors can implement a filter to detect transactions occurring on weekends, recognizing them as frequently associated with fraudulent activities – there is a risk that auditors may overlook certain risky records if they fail to identify potential underlying issues. To explore potential risks in the GL, we introduce unsupervised outlier detection methods to identify records that deviate from the normal patterns in a population. The outlier detection process is independent of human guidance, defining the normal patterns through the method itself rather than 5 auditors’ judgement. Thus, there is a chance that the method uncovers underlying abnormality in the GL that auditors do not expect."

### Wei 2024 S.14 (Wissensgewinn / Loop)
"After investigating the exceptional outliers, auditors can draw a conclusion about their risks. Auditors can either use a binary label (e.g., whether the outlier is a misstatement or not) or a risk level (e.g., low, medium, or high), depending on their judgment during the investigation.  Another analysis is conducted to test whether additional insights are gained through the investigation of the outlier detection results. We argue that when auditors identify unexpected misstatements or assign an increasing risk level to an observation, they gain new risk-related insights through the outliers. In the second condition, a full-population testing technique based on auditors’ judgment (e.g. the weighted-risk-filter technique) needs to be applied first so that we can compare risk assessment results based on the auditors’ judgment and the MODF. When the newly assigned risk level for a given outlier is greater than the existing one, it indicates that auditors have obtained new, useful knowledge during the investigation of exceptional outliers."



-------------------
## Verfahren mit der Materialität

### Gronewald 2026 S.22 (Aufruf Materialität in einem hybriden Modell zu integrieren)
"This problem is intensified by the fact that materiality is almost never explicitly taken into account in model design and evaluation. From the perspective of the audit domain, statistically conspicuous findings may be considered irrelevant, while statistically insignificant entries may still be relevant depending on the semantic context. In other words, materiality determines relevance or irrelevance. Thus, the current literature integrates both accounting and audit semantics only partially into data representation, model design, and evaluation."

### Bakumenko 2022 S.10 (Warum der Amount rausgelassen werden sollte und wo er stattdessen verwendet werden kann)
"Monetary amount can be useful in understanding ratios and monetary deviations, while for the data anomaly scope that is defined in Table 5, this feature has no relevance. In this work, we define an anomaly as a positive class with values of 1. Having AMOUNT attribute in the training model training process will potentially create monetary-based outliers that would increase the false-positive (false-anomalies) rate and will not contribute in finding anomalies of the described types. An effective date of the record in this sense will also create more distortion. The idea of using only categorical values for this purpose is supported in the published study [13]."

### Gronewald 2024 S.8 (Als Anreiz dafür das es verschiede Wege gibt mit dem Amount umzugehen und mein Porzess einen neuen vorschlägt)
Other important attributes such as the account (gl_account), the account name (gl_account_name) and the amount were also recorded. How the account in question is posted is described by the debit/credit flag (cd_flag) of the respective line item.

### Wei 2024 S.11 (Explizite Empfehlung den Amount bei Code Combination check rauszulassen)
"Third, numerical variables should be normalized to ensure their comparability. Otherwise, extreme variable values would dominate the outlier detection results....Third, numerical variables should be normalized to ensure their comparability. Otherwise, extreme variable values would dominate the outlier detection results."

### Wei 2024 S.14 (Materialität als Prioritätsmerkmal)
"we apply a two-stage filtering process to prioritize outliers to be investigated. At stage one, a threshold for the outlying degree above which observations are notable outliers is set as a percentile for the outlier scores, Z-scores, and cluster sizes. At stage two, a dollar value serves as another threshold to filter out notable outliers with immaterial amounts."

### Gronewald 2026 S.23
"Most studies continue to assess anomaly-detection systems using model-centric metrics such as precision, recall, F-score, and ROC AUC. While important, these metrics do not yet capture the real-world utility for auditors and their workflows. Accordingly, a useful system must incorporate costeffective prioritization strategies suited to severely limited review capacity. Furthermore, it must surface potentially relevant entries while keeping false positives manageable, setting thresholds transparently, and presenting results so that auditors can allocate attention efficiently. Materiality must therefore be modeled explicitly, given its significance for the financial statements under audit. In the future, this approach could be enriched with additional perspectives, such as counterfactual explanations and uncertainty quantification, to provide further context, and expanded with the help of LLMs to generate more adaptive explanations for feedback acquisition and recommendations for follow-up actions."