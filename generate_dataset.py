import os
import random
import uuid

# Configuration
NUM_DOCS = 50
OUTPUT_DIR = "uploads/legal_corpus"

os.makedirs(OUTPUT_DIR, exist_ok=True)

companies_1 = ["Acme Corp", "Globex Corporation", "Soylent Corp", "Initech", "Umbrella Corp", "Stark Industries", "Wayne Enterprises", "Cyberdyne Systems", "Oscorp", "Massive Dynamic"]
companies_2 = ["Hooli", "Pied Piper", "Aviato", "Endframe", "Raviga", "Bream Hall", "Erlich Bachman Inc", "Jin Yang Corp", "Gavin Belson Enterprises", "Nucleus"]

doc_types = [
    {
        "type": "Non-Disclosure Agreement (NDA)",
        "template": """NON-DISCLOSURE AGREEMENT

This Non-Disclosure Agreement (this "Agreement") is entered into as of {date}, by and between {company_a} ("Disclosing Party") and {company_b} ("Receiving Party").

1. Confidential Information: "Confidential Information" means all non-public information disclosed by Disclosing Party to Receiving Party, whether orally or in writing, that is designated as confidential or that reasonably should be understood to be confidential given the nature of the information and the circumstances of disclosure. Specifically, this includes the project codenamed {project}.

2. Obligations: The Receiving Party agrees to use the Confidential Information solely for the purpose of {purpose}. The Receiving Party agrees to take all reasonable steps to protect the Confidential Information, which shall be at least the same degree of care it uses to protect its own confidential information, but in no event less than reasonable care.

3. Exclusions: Confidential Information does not include information that: (a) is or becomes generally known to the public through no fault or breach of this Agreement by the Receiving Party; (b) is rightfully known by the Receiving Party at the time of disclosure without an obligation of confidentiality; (c) is independently developed by the Receiving Party without use of the Disclosing Party's Confidential Information.

4. Term: The obligations of confidentiality under this Agreement shall survive for a period of {years} years from the date of disclosure.

5. Governing Law: This Agreement shall be governed by the laws of the State of {state}.

IN WITNESS WHEREOF, the parties have executed this Agreement as of the date first above written.

{company_a}
By: ____________________

{company_b}
By: ____________________
"""
    },
    {
        "type": "Master Service Agreement (MSA)",
        "template": """MASTER SERVICE AGREEMENT

This Master Service Agreement ("MSA") is made effective as of {date}, by and between {company_a} ("Service Provider") and {company_b} ("Client").

1. Services: Service Provider agrees to provide the services described in one or more Statements of Work ("SOW") executed by the parties (the "Services"). This MSA sets forth the general terms and conditions under which Service Provider will perform the Services.

2. Payment Terms: Client agrees to pay Service Provider the fees set forth in each SOW. Invoices will be submitted {billing_cycle}. Payment is due within {net_days} days of the invoice date. Late payments shall accrue interest at a rate of 1.5% per month.

3. Intellectual Property: Unless otherwise specified in an SOW, all intellectual property rights in any deliverables created specifically for Client under an SOW shall be owned by {owner}.

4. Limitation of Liability: IN NO EVENT SHALL EITHER PARTY BE LIABLE FOR ANY INDIRECT, INCIDENTAL, SPECIAL, OR CONSEQUENTIAL DAMAGES ARISING OUT OF OR IN CONNECTION WITH THIS MSA. 

5. Termination: Either party may terminate this MSA for convenience upon {termination_notice} days prior written notice to the other party.

6. Jurisdiction: Disputes shall be resolved in the courts of {state}.

Signatures:
{company_a} ____________  {company_b} ____________
"""
    },
    {
        "type": "Employment Agreement",
        "template": """EMPLOYMENT AGREEMENT

This Employment Agreement is made between {company_a} ("Employer") and John/Jane Doe ("Employee"), effective as of {date}.

1. Position: Employee will serve as {role}, reporting to the {manager_role}. Employee's primary duties include {purpose}.

2. Compensation: Employee's base salary will be ${salary} per year, payable in accordance with Employer's standard payroll practices. Employee is also eligible for an annual bonus of up to {bonus_pct}% of base salary.

3. At-Will Employment: Employment with Employer is "at-will," meaning that either Employee or Employer may terminate the employment relationship at any time, with or without cause or notice.

4. Confidentiality and Inventions: Employee agrees to sign and be bound by Employer's standard Confidentiality and Invention Assignment Agreement.

5. Non-Compete: During the term of employment and for a period of {years} year(s) thereafter, Employee shall not directly or indirectly engage in any business that competes with Employer in the State of {state}.

Employer: {company_a}
Employee: ___________________
"""
    }
]

projects = ["Project Apollo", "Project Zeus", "Project Athena", "Project Hermes", "Project Titan", "Project Valkyrie", "Project Nexus", "Project Orion", "Project Genesis", "Project Phoenix"]
purposes = ["evaluating a potential business relationship", "exploring a joint venture", "software development collaboration", "marketing partnership", "merger and acquisition discussions"]
states = ["California", "New York", "Texas", "Delaware", "Washington", "Illinois", "Florida", "Nevada"]
billing_cycles = ["monthly", "quarterly", "bi-weekly", "upon project completion"]
roles = ["Senior Software Engineer", "Product Manager", "Director of Marketing", "VP of Sales", "Data Scientist", "Chief Technology Officer"]
manager_roles = ["CEO", "CTO", "VP of Engineering", "Head of Product", "CMO"]

def generate_document(index):
    doc_type = random.choice(doc_types)
    company_a = random.choice(companies_1)
    company_b = random.choice(companies_2)
    date = f"2023-{random.randint(1,12):02d}-{random.randint(1,28):02d}"
    
    kwargs = {
        "company_a": company_a,
        "company_b": company_b,
        "date": date,
        "state": random.choice(states),
        "years": random.randint(1, 5),
        "project": random.choice(projects),
        "purpose": random.choice(purposes),
        "billing_cycle": random.choice(billing_cycles),
        "net_days": random.choice([15, 30, 45, 60]),
        "owner": random.choice(["Client", "Service Provider"]),
        "termination_notice": random.choice([30, 60, 90]),
        "role": random.choice(roles),
        "manager_role": random.choice(manager_roles),
        "salary": random.randint(90000, 250000),
        "bonus_pct": random.randint(5, 25)
    }
    
    content = doc_type["template"].format(**kwargs)
    
    # Generate unique filename
    doc_id = uuid.uuid4().hex[:8]
    filename = f"{doc_type['type'].replace(' ', '_').replace('(', '').replace(')', '')}_{doc_id}.txt"
    filepath = os.path.join(OUTPUT_DIR, filename)
    
    with open(filepath, "w") as f:
        f.write(content)

def main():
    print(f"Generating {NUM_DOCS} legal documents...")
    for i in range(NUM_DOCS):
        generate_document(i)
    print("Done!")

if __name__ == "__main__":
    main()
