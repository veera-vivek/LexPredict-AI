import re
from typing import List, Dict, Any
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Curated landmark legal precedents grounded in actual historical jurisprudence
# Explicitly partitioned by Jurisdiction to avoid misleading cross-jurisdictional citations
HISTORICAL_PRECEDENTS: List[Dict[str, Any]] = [
    # ------------------ INDIAN SUPREME COURT PRECEDENTS ------------------
    {
        "id": "ind-bhajan-lal-1992",
        "case_name": "State of Haryana v. Bhajan Lal",
        "citation": "1992 Supp (1) SCC 335 / AIR 1992 SC 604",
        "jurisdiction": "Supreme Court of India",
        "year": 1992,
        "court_level": "Supreme Court of India (Appellate Criminal)",
        "applicable_sections": ["Section 482 CrPC", "Section 154 CrPC", "Section 120B IPC", "Section 420 IPC"],
        "procedural_stage": "FIR / Pre-Trial Investigation Stage",
        "legal_issue": "Parameters and judicial guidelines for quashing an FIR or criminal complaint at the threshold stage under Section 482 CrPC.",
        "legal_principle": (
            "Laid down the definitive seven-point test for quashing an FIR. "
            "At the stage of FIR or investigation, allegations must be taken at face value without entering into "
            "an enquiry as to the genuineness or truthfulness of the allegations. The police have statutory authority "
            "to investigate cognizable offences without premature judicial interference unless an abuse of process is manifest."
        ),
        "outcome": "FIR investigation restored; arbitrary quashing reversed; statutory investigatory primacy upheld.",
        "precedent_authority": "Binding Indian Supreme Court Precedent",
        "facts_summary": (
            "Criminal complaint and FIR registered alleging corrupt practices, accumulation of disproportionate assets, "
            "and criminal conspiracy under Section 120B and Section 420 IPC. The High Court had prematurely quashed the FIR "
            "before completion of the police investigation. The Supreme Court reversed the quashing, ruling that so long as "
            "an FIR prima facie discloses a cognizable offence, investigation must proceed unhampered."
        )
    },
    {
        "id": "ind-rk-srivastava-1989",
        "case_name": "State of U.P. v. R.K. Srivastava & Ors.",
        "citation": "(1989) 4 SCC 59 / AIR 1989 SC 2222",
        "jurisdiction": "Supreme Court of India",
        "year": 1989,
        "court_level": "Supreme Court of India",
        "applicable_sections": ["Section 120B IPC", "Section 406 IPC", "Section 420 IPC", "Section 482 CrPC"],
        "procedural_stage": "FIR Quashing / Criminal Conspiracy in Financial Offences",
        "legal_issue": "Whether an FIR alleging cheating, criminal breach of trust, and conspiracy can be quashed if basic ingredients are not disclosed.",
        "legal_principle": (
            "If the allegations in the FIR or complaint, taken at their face value and accepted in their entirety, "
            "do not constitute the essential ingredients of cheating under Section 420 or criminal breach of trust "
            "under Section 406 IPC, continuing the criminal proceedings constitutes an abuse of the judicial process."
        ),
        "outcome": "Quashing of FIR proceedings affirmed; distinction between breach of contract and criminal cheating enforced.",
        "precedent_authority": "Binding Indian Supreme Court Precedent",
        "facts_summary": (
            "Bank officials and corporate representatives were named in an FIR under Sections 120B, 420, and 406 IPC "
            "in relation to loan sanctions and alleged financial irregularities. The Supreme Court affirmed the quashing "
            "of the FIR because there was no fraudulent or dishonest intention shown at the inception of the transaction."
        )
    },
    {
        "id": "ind-sahara-sebi-2012",
        "case_name": "Sahara India Real Estate Corp. Ltd. v. SEBI",
        "citation": "(2013) 1 SCC 1",
        "jurisdiction": "Supreme Court of India",
        "year": 2012,
        "court_level": "Supreme Court of India (Civil Appellate)",
        "applicable_sections": ["SEBI Act 1992", "Companies Act", "Chit Funds / CIS Regulations"],
        "procedural_stage": "Final Judicial Appeal",
        "legal_issue": "Legality of public investor deposit schemes disguised as private placement bonds without statutory regulatory approvals.",
        "legal_principle": (
            "Any scheme collecting funds from fifty or more persons from the public constitutes a public offer "
            "subject to statutory regulatory compliance. Schemes collecting money from millions of small investors under "
            "the guise of private placement or chit collections are unauthorized Collective Investment Schemes subject to refund."
        ),
        "outcome": "Appeal dismissed; entities directed to deposit over Rs 24,000 crores with 15% interest for investor refunds.",
        "precedent_authority": "Binding Indian Supreme Court Precedent",
        "facts_summary": (
            "Companies mobilized thousands of crores from millions of rural and urban small investors through Optionally Fully "
            "Convertible Debentures (OFCDs) and unregistered deposit receipts without filing a prospectus with SEBI. "
            "The Supreme Court affirmed stringent regulatory protection for innocent depositors and ordered refund with interest."
        )
    },
    {
        "id": "ind-popli-cbi-2003",
        "case_name": "Ram Narayan Popli v. Central Bureau of Investigation (CBI)",
        "citation": "(2003) 3 SCC 641 / AIR 2003 SC 2748",
        "jurisdiction": "Supreme Court of India",
        "year": 2003,
        "court_level": "Supreme Court of India (Criminal Appellate)",
        "applicable_sections": ["Section 120B IPC", "Section 409 IPC", "Section 420 IPC", "Prevention of Corruption Act"],
        "procedural_stage": "Appellate Judgment on CBI Financial Scam Investigation",
        "legal_issue": "Standard of proof required to establish criminal conspiracy and breach of trust in complex financial frauds and fund diversions.",
        "legal_principle": (
            "Direct evidence in criminal conspiracy under Section 120B IPC is seldom available. "
            "Conspiracy must be inferred from surrounding circumstances, unauthorized diversion of public or investor funds, "
            "and deceptive conduct designed to produce illicit personal gains."
        ),
        "outcome": "Conviction under IPC Sections 120B and 409 affirmed; CBI investigation findings sustained.",
        "precedent_authority": "Binding Indian Supreme Court Precedent",
        "facts_summary": (
            "CBI investigated massive financial securities fraud involving unauthorized diversion of public and bank funds into "
            "broker accounts under the guise of investment. The Supreme Court held that financial intermediaries who divert "
            "investor deposits commit criminal breach of trust and punishable criminal conspiracy."
        )
    },
    {
        "id": "ind-lalita-kumari-2014",
        "case_name": "Lalita Kumari v. Government of U.P.",
        "citation": "(2014) 2 SCC 1 / AIR 2014 SC 187",
        "jurisdiction": "Supreme Court of India (Constitution Bench)",
        "year": 2014,
        "court_level": "Supreme Court of India (Constitution Bench)",
        "applicable_sections": ["Section 154 CrPC", "Article 21 Constitution of India"],
        "procedural_stage": "Writ Petition / Constitutional Interpretation",
        "legal_issue": "Whether registration of an FIR under Section 154 CrPC is mandatory upon receipt of cognizable offence information.",
        "legal_principle": (
            "Registration of an FIR is mandatory under Section 154 of CrPC if information discloses commission of a cognizable offence. "
            "An FIR is purely an information report initiating investigation and does NOT determine guilt or constitute substantive evidence."
        ),
        "outcome": "Constitution Bench guidelines issued; mandatory FIR registration reaffirmed with narrow exceptions for preliminary enquiry.",
        "precedent_authority": "Binding Indian Supreme Court Precedent",
        "facts_summary": (
            "Writ petition concerning refusal of police officers to register FIR in a cognizable offence without preliminary investigation. "
            "The 5-Judge Constitution Bench ruled that police have no discretion to refuse registration of an FIR if cognizable allegations are made."
        )
    },

    # ------------------ U.S. SUPREME COURT LANDMARK PRECEDENTS ------------------
    {
        "id": "us-miranda-1966",
        "case_name": "Miranda v. Arizona",
        "citation": "384 U.S. 436 (1966)",
        "jurisdiction": "Supreme Court of the United States",
        "year": 1966,
        "court_level": "Supreme Court of the United States",
        "applicable_sections": ["Fifth Amendment Privilege Against Self-Incrimination", "Sixth Amendment Right to Counsel"],
        "procedural_stage": "Final Appellate Review",
        "legal_issue": "Admissibility of statements obtained from an individual during custodial police interrogation without procedural safeguards.",
        "legal_principle": (
            "The Fifth Amendment requires police officers to advise a suspect in custody of their rights to remain silent "
            "and to have an attorney present before interrogation; otherwise confessions are inadmissible."
        ),
        "outcome": "Reversed in favor of Ernesto Miranda (Petitioner).",
        "precedent_authority": "Binding U.S. Supreme Court Landmark Authority",
        "facts_summary": (
            "Ernesto Miranda was arrested and questioned for two hours without counsel or warning of constitutional rights, "
            "yielding a signed confession admitted at trial. The Supreme Court reversed his conviction."
        )
    },
    {
        "id": "us-riley-2014",
        "case_name": "Riley v. California",
        "citation": "573 U.S. 373 (2014)",
        "jurisdiction": "Supreme Court of the United States",
        "year": 2014,
        "court_level": "Supreme Court of the United States",
        "applicable_sections": ["Fourth Amendment Search and Seizure", "Exigent Circumstances Doctrine"],
        "procedural_stage": "Final Appellate Review",
        "legal_issue": "Whether police officers may conduct a warrantless search of digital information on a cell phone seized incident to arrest.",
        "legal_principle": (
            "The search-incident-to-arrest exception does not apply to digital data on cell phones. Police must generally "
            "secure a warrant before inspecting the digital contents of a modern mobile device."
        ),
        "outcome": "Reversed in favor of David Leon Riley (Petitioner).",
        "precedent_authority": "Binding U.S. Supreme Court Landmark Authority",
        "facts_summary": (
            "Police searched digital photos and video messages on Riley's smart phone without a warrant following a traffic stop arrest. "
            "The Supreme Court unanimously held the warrantless digital search violated Fourth Amendment privacy protections."
        )
    },
    {
        "id": "us-citizens-united-2010",
        "case_name": "Citizens United v. Federal Election Commission",
        "citation": "558 U.S. 310 (2010)",
        "jurisdiction": "Supreme Court of the United States",
        "year": 2010,
        "court_level": "Supreme Court of the United States",
        "applicable_sections": ["First Amendment Free Speech", "Bipartisan Campaign Reform Act (BCRA)"],
        "procedural_stage": "Direct Appeal",
        "legal_issue": "Constitutionality of federal statutory limits on corporate independent expenditures for political speech.",
        "legal_principle": (
            "Political speech is indispensable to a democracy; political spending is protected under the First Amendment. "
            "The government may not prohibit corporations or labor unions from making independent expenditures for political communications."
        ),
        "outcome": "Reversed in favor of Citizens United (Petitioner).",
        "precedent_authority": "Binding U.S. Supreme Court Landmark Authority",
        "facts_summary": (
            "Nonprofit corporation produced a political documentary about Hillary Clinton and challenged BCRA provisions banning "
            "corporate-funded electioneering communications within 30 days of primary elections."
        )
    },
    {
        "id": "us-brown-1954",
        "case_name": "Brown v. Board of Education",
        "citation": "347 U.S. 483 (1954)",
        "jurisdiction": "Supreme Court of the United States",
        "year": 1954,
        "court_level": "Supreme Court of the United States",
        "applicable_sections": ["Fourteenth Amendment Equal Protection Clause"],
        "procedural_stage": "Appellate Review",
        "legal_issue": "Whether state-enforced racial segregation in public schools violates the Equal Protection Clause.",
        "legal_principle": (
            "Separate educational facilities are inherently unequal. De jure racial segregation generates a feeling of inferiority "
            "in the hearts and minds of students, violating the Fourteenth Amendment."
        ),
        "outcome": "Reversed in favor of Oliver Brown et al. (Petitioner).",
        "precedent_authority": "Binding U.S. Supreme Court Landmark Authority",
        "facts_summary": (
            "African American students were denied admission to public schools attended by white students under state laws "
            "permitting segregation under the 'separate but equal' doctrine of Plessy v. Ferguson."
        )
    },
    {
        "id": "us-terry-1968",
        "case_name": "Terry v. Ohio",
        "citation": "392 U.S. 1 (1968)",
        "jurisdiction": "Supreme Court of the United States",
        "year": 1968,
        "court_level": "Supreme Court of the United States",
        "applicable_sections": ["Fourth Amendment Reasonable Searches"],
        "procedural_stage": "Appellate Review",
        "legal_issue": "Whether a police officer may stop and frisk an individual on the street without probable cause for an arrest.",
        "legal_principle": (
            "A police officer may conduct a brief investigatory stop and pat-down frisk of outer clothing if the officer "
            "has reasonable articulable suspicion that criminal activity is afoot and the suspect is armed and dangerous."
        ),
        "outcome": "Affirmed in favor of State of Ohio (Respondent).",
        "precedent_authority": "Binding U.S. Supreme Court Landmark Authority",
        "facts_summary": (
            "A plainclothes detective observed Terry and another man repeatedly pacing in front of a store window. Suspecting an armed robbery, "
            "the detective stopped them, patted them down, and recovered concealed handguns."
        )
    }
]

class PrecedentMatcher:
    def __init__(self):
        self.precedents = HISTORICAL_PRECEDENTS
        # Precompute TF-IDF vectorizer over precedent corpus
        corpus = [
            f"{p['case_name']} {' '.join(p['applicable_sections'])} {p['legal_issue']} {p['facts_summary']} {p['legal_principle']}"
            for p in self.precedents
        ]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words='english', min_df=1)
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)

    def match(self, input_text: str, top_k: int = 3, target_jurisdiction: str = None) -> List[Dict[str, Any]]:
        """
        Calculates cosine similarity between input document and curated historical cases,
        with bonus weighting for section numbers and legal statutory matches.
        """
        if not input_text or len(input_text.strip()) < 10:
            return []

        input_vec = self.vectorizer.transform([input_text])
        sims = cosine_similarity(input_vec, self.tfidf_matrix)[0]

        matches = []
        input_lower = input_text.lower()

        # Detect jurisdiction of input
        is_indian_doc = bool(re.search(r'\b(fir|ipc|crpc|cbi|police station|high court of|delhi|mumbai|odisha|bengal|bhubaneswar|chit fund)\b', input_lower))

        for idx, p in enumerate(self.precedents):
            sim_score = float(sims[idx])

            # Section overlap boost
            section_overlap = 0
            for sec in p['applicable_sections']:
                # Clean sec to simple token (e.g., '120B', '420', '406', '154', 'fourth amendment')
                sec_tokens = re.findall(r'\b\d+[a-zA-Z]?\b', sec)
                for st in sec_tokens:
                    if st.lower() in input_lower:
                        section_overlap += 1

            # Jurisdiction alignment boost
            p_is_indian = "India" in p['jurisdiction']
            if is_indian_doc and p_is_indian:
                sim_score += 0.15
            elif (not is_indian_doc) and (not p_is_indian):
                sim_score += 0.10

            sim_score += min(0.20, section_overlap * 0.08)

            # Cap similarity percentage realistically between 25% and 94%
            sim_pct = round(min(94.0, max(28.0, sim_score * 100)), 1)

            matches.append({
                "case_name": p["case_name"],
                "citation": p["citation"],
                "jurisdiction": p["jurisdiction"],
                "year": p["year"],
                "court_level": p["court_level"],
                "applicable_sections": p["applicable_sections"],
                "procedural_stage": p["procedural_stage"],
                "legal_issue": p["legal_issue"],
                "legal_principle": p["legal_principle"],
                "outcome": p["outcome"],
                "similarity_score_pct": sim_pct,
                "precedent_authority": p["precedent_authority"],
                "is_direct_authority": (is_indian_doc and p_is_indian) or ((not is_indian_doc) and (not p_is_indian)),
                "jurisdiction_note": (
                    "Direct Precedential Jurisprudence"
                    if ((is_indian_doc and p_is_indian) or ((not is_indian_doc) and (not p_is_indian)))
                    else "Comparative Legal Benchmark (Cross-Jurisdictional Reference)"
                )
            })

        # Sort by similarity score descending
        matches.sort(key=lambda x: x["similarity_score_pct"], reverse=True)
        return matches[:top_k]

precedent_matcher = PrecedentMatcher()

