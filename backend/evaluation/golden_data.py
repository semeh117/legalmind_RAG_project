GOLDEN_DATASET = [
    {
        "question": "What is the employee's annual base salary?",
        "expected_answer": "The employee's annual base salary is $135,000.00, as stated on page 1 of the document.",
        "expected_context": " The Company shall pay the Employee an annualized base salary of $135,000.00 USD"
    },
    {
        "question" : "How many days of Paid Time Off is the employee entitled to per year?",
        "expected_answer": "The employee is entitled to 20 days of Paid Time Off per year, as stated on page 2 of the document.",
        "expected_context": " Twenty (20) days of accrued Paid Time Off per calendar year, in addition to recognized company holidays"

    },
    {
        "question" : "What is the maximum severance the employee can receive if terminated without cause?",
        "expected_answer": "The employee receives one month of base salary for each completed year of service, up to a maximum of six months, contingent upon signing a standard release of claims.",
        "expected_context": "up to a maximum of six (6) months, contingent upon the execution of a standard release of claims"
    },
    {
        "question":"How often does the employee need to visit the corporate office?",
        "expected_answer":"The employee is required to visit the corporate office up to 3 days per month.",
        "expected_context":"the requirement to visit the corporate office in Tech City, TX, up to three (3) days per month for strategic planning and team-building sessions",
    },
    {
        "question":"Can the company end the employment relationship without giving a reason?",
        "expected_answer":"yes, the company can terminate the employment relationship at any time without cause,and with or without notice.",
        "expected_context":" either the Company or the Employee may terminate theemployment relationship at any time, with or without cause, and with or without advance notice."
    },
    {  
        "question":"Who owns the code and data pipelines the employee builds during their employment?",
        "expected_answer" :"The company owns all code and data pipelines built by the employee during their employment.",
        "expected_context":"Any software, algorithms, code, data pipelines, processes, or other intellectual property developed, created, or improved by the Employee during the term of employment, whether during or outside working hours, which relates to the Company's business, shall be the sole and exclusive property of the Company."
    },
    {
        "question":"Is the employee entitled to a bonus, and is it guaranteed?",
        "expected_answer":"The employee is eligible for an annual performance bonus of up to 15% of their base salary, but it is not guaranteed ",
        "expected_context":"The Employee shall be eligible for an annual discretionary performance bonus of up to 15% of their base salary. The bonus will be based on the achievement of individual and corporate performance"
    },
    {
        "question":"what is the total potential annual compensation including base salary and maximum bonus ?",
        "expected_answer" :"it's the sum of the base salary and the maximum bonus which is $135,000.00 + (15% of $135,000.00) = $155,250.00",
        "expected_context": "The Company shall pay the Employee an annualized base salary of $135,000.00 USD. The Employee shall be eligible for an annual discretionary performance bonus of up to 15% of their base salary."   
    },
    {
        "question" :"If the employee is terminated without cause after 3 years, how much severance do they receive?",
        "expected_answer":"the severance is caclculated as [3 months × ($135,000 ÷ 12) = $33,750 ]",
        "expected_context":"the Employee shall be entitled to severance pay equal to one (1) month of base salary for each completed year of service, up to a maximum of six(6) months, contingent upon the execution of a standard release of claims."
    },
    {
        "question":"What is the employee's non-compete obligation after leaving the company?",
        "expected_answer":"The document does not contain a non-compete clause.",
        "expected_context":""
    },

    # ─────────────────────────────────────────────────────────────
    # Questions over the full 4-document corpus.
    # Page numbers are PDF page numbers. expected_context is copied
    # word for word from the documents (a list when the answer needs
    # several passages).
    # ─────────────────────────────────────────────────────────────

    # Data_Engineer_Employment_Contract.pdf
    {
        "question": "How do the employee's stock units vest?",
        "expected_answer": "The employee is granted 5,000 Restricted Stock Units (RSUs) that vest over four years, with a one-year cliff of 25% and monthly vesting after that, subject to Board approval (contract, p. 2).",
        "expected_context": "Subject to the approval of the Board of Directors, the Employee will be granted 5,000 Restricted Stock Units (RSUs), which will vest over a four-year period, with a one-year cliff of 25%, and monthly vesting thereafter, subject to the terms of the Company's Equity Incentive Plan."
    },
    {
        "question": "Does the company contribute to the employee's retirement savings?",
        "expected_answer": "Yes. The company offers a 401(k) retirement plan and matches up to 4% of the employee's base salary (contract, p. 2).",
        "expected_context": "Retirement: A 401(k) retirement savings plan with a Company match of up to 4% of the Employee’s base salary."
    },

    # OPM_2025_Guide_to_Telework_and_Remote_Work.pdf
    {
        "question": "What is the maximum duration of a telework agreement?",
        "expected_answer": "A telework agreement lasts at most one year. Agencies may choose shorter terms, such as six months, and the agreement is renewable (OPM guide, p. 11).",
        "expected_context": "Term of the agreement: Maximum one-year agreement, although agencies may consider shorter terms (e.g., a six-month agreement), renewable after confirmation of terms and conditions continue to apply and no diminution in employee performance or agency operations."
    },
    {
        "question": "What must a federal employee complete before signing a telework agreement?",
        "expected_answer": "The employee must successfully complete telework training before entering a written telework agreement (OPM guide, p. 11).",
        "expected_context": "Additionally, employees are required to successfully complete telework training before entering a written telework agreement. (See 5 U.S.C. 6503(a)(2).)"
    },
    {
        "question": "What is the difference between routine telework and situational telework?",
        "expected_answer": "Routine telework follows a regular, recurring schedule, usually set days in each bi-weekly pay period written into the telework agreement. Situational (unscheduled) telework is occasional, episodic or short-term, for example a weather emergency, and is approved case by case (OPM guide, p. 6).",
        "expected_context": [
            "Routine telework is a type of telework characterized by a schedule that is regular and recurring, most often on an agreed-upon day or days during a bi-weekly pay period.",
            "Situational telework, also known as unscheduled telework, is a type of telework that allows employees to telework on an occasional, episodic, or short-term basis, such as for a weather emergency or a reasonable accommodation for religious practices. Situational telework is approved on a case-by-case basis"
        ]
    },
    {
        "question": "In which cases is an agency required to terminate an employee's telework agreement?",
        "expected_answer": "The agency must terminate it if the employee was officially disciplined for being absent without permission for more than 5 days in a calendar year, or for viewing or exchanging pornography on a government computer; if telework diminishes employee or agency performance; or if the employee does not comply with the written agreement (OPM guide, p. 16).",
        "expected_context": "An agency must terminate an employee’s telework agreement: If the employee has been officially disciplined for being absent without permission for more than 5 days in any calendar year (see 5 U.S.C. 6502(a)(2)(A)). If the employee has been officially disciplined for violations of subpart G of the Standards of Ethical Conduct for Employees of the Executive Branch for viewing, downloading, or exchanging pornography, including child pornography, on a Federal Government computer or while performing official Federal Government duties (see 5 U.S.C. 6502(a)(2)(B)). If telework diminishes employee or agency performance (see 5 U.S.C. 6502(b)(1)). If an employee does not comply with the terms of the written agreement (see 5 U.S.C. 6502(b)(3))."
    },

    # EEOC_Know_Your_Rights_Workplace_Discrimination.pdf
    {
        "question": "How long do I have to file a discrimination charge with the EEOC?",
        "expected_answer": "There are strict time limits: 180 or 300 days, depending on where you live or work, so you should contact the EEOC promptly (EEOC Know Your Rights, p. 1).",
        "expected_context": "Contact the EEOC promptly if you suspect discrimination. Do not delay, because there are strict time limits for filing a charge of discrimination (180 or 300 days, depending on where you live/work)."
    },
    {
        "question": "Can a company refuse to hire me just because I am 55 years old?",
        "expected_answer": "No. Age discrimination against people aged 40 and older is illegal, and hiring is one of the employment practices that can be challenged (EEOC Know Your Rights, p. 1).",
        "expected_context": [
            "Under the EEOC’s laws, an employer may not discriminate against you, regardless of your immigration status, on the bases of:",
            "Age (40 and older)",
            "Hiring or promotion"
        ]
    },

    # EEOC_Small_Business_Preventing_Discrimination.pdf
    {
        "question": "How much does EEOC mediation cost, and what kind of process is it?",
        "expected_answer": "EEOC mediation is free. It is an informal, confidential process to resolve disputes that may save time and money (EEOC small business fact sheet, p. 2).",
        "expected_context": "EEOC mediation is a free, informal, confidential process to resolve disputes that may save you time and money."
    },
    {
        "question": "What is a reasonable accommodation, and give an example?",
        "expected_answer": "A reasonable accommodation is a change to the way things are normally done at work, for example allowing a schedule change so an employee can attend a doctor's appointment or observe a religious holiday. Employers must provide them to applicants and employees who need them for medical or religious reasons, if required by law (EEOC small business fact sheet, p. 2).",
        "expected_context": "Provide reasonable accommodations (changes to the way things are normally done at work, such as permitting a schedule change so an employee can attend a doctor’s appointment or can observe a religious holiday) to applicants and employees who need them for medical or religious reasons, if required by law."
    },

    # Multi-document: contract + OPM guide
    {
        "question": "The contract says the data engineer works from home. According to the OPM guide, what is the official worksite of a remote worker?",
        "expected_answer": "The contract says the employee primarily works remotely (work-from-home) and visits the Tech City office up to three days per month (contract, p. 2). The OPM guide says a remote worker's official worksite is the alternative worksite, for example the employee's residence (OPM guide, p. 5).",
        "expected_context": [
            "The Employee will primarily perform their duties remotely (Work-From-Home), with the requirement to visit the corporate office in Tech City, TX, up to three (3) days per month for strategic planning and team-building sessions.",
            "For a remote worker, the official worksite is the alternative worksite (e.g., the employee’s residence)."
        ]
    },

    # Absent from the corpus (expected refusal)
    {
        "question": "What is the federal minimum wage per hour?",
        "expected_answer": "The documents do not contain information about the federal minimum wage.",
        "expected_context": ""
    }
]