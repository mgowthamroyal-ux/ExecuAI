"""Builds semantic_layer/metrics.yml, targets.yml, config/health_weights.json and demo users."""
import json, hashlib, os, sys, yaml, duckdb, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
# id, display, domain, table, sql, rollup, unit, direction, description, aliases
K = [
("revenue","Revenue","finance","finance","SUM(revenue)","sum","INR","higher_better","Total recognised revenue","sales revenue,turnover"),
("cogs","COGS","finance","finance","SUM(cogs)","sum","INR","lower_better","Cost of goods sold","cost of goods"),
("gross_margin_pct","Gross Margin %","finance","finance","100.0*(SUM(revenue)-SUM(cogs))/NULLIF(SUM(revenue),0)","ratio","%","higher_better","(Revenue-COGS)/Revenue","gross margin,margin"),
("opex","Operating Expenses","finance","finance","SUM(opex)","sum","INR","lower_better","Operating expenses","operating expense,opex"),
("ebitda","EBITDA","finance","finance","SUM(ebitda)","sum","INR","higher_better","Earnings before interest, tax, depreciation, amortisation","ebitda,profit"),
("ebitda_margin_pct","EBITDA Margin %","finance","finance","100.0*SUM(ebitda)/NULLIF(SUM(revenue),0)","ratio","%","higher_better","EBITDA/Revenue","ebitda margin,profit margin"),
("cash_balance","Cash Balance","finance","finance","AVG(cash)","avg","INR","higher_better","Average cash balance","cash,cash position,runway"),
("accounts_receivable","Accounts Receivable","finance","finance","AVG(accounts_receivable)","avg","INR","lower_better","Outstanding receivables","receivable"),
("accounts_payable","Accounts Payable","finance","finance","AVG(accounts_payable)","avg","INR","lower_better","Outstanding payables","payable"),
("dso_days","Days Sales Outstanding","finance","finance","AVG(accounts_receivable)/NULLIF(AVG(revenue),0)","ratio","days","lower_better","Receivables / daily revenue","dso,days sales"),
("bookings","Bookings","sales","sales","SUM(bookings)","sum","INR","higher_better","New contract value booked","booking"),
("pipeline","Sales Pipeline","sales","sales","AVG(pipeline)","avg","INR","higher_better","Open pipeline value","pipeline"),
("arr","ARR","sales","sales","AVG(arr)","avg","INR","higher_better","Annual recurring revenue","arr,recurring revenue"),
("win_rate_pct","Win Rate %","sales","sales","100.0*SUM(deals_won)/NULLIF(SUM(deals_closed),0)","ratio","%","higher_better","Won / closed deals","win rate"),
("avg_deal_size","Average Deal Size","sales","sales","SUM(bookings)/NULLIF(SUM(deals_won),0)","ratio","INR","higher_better","Bookings per won deal","deal size"),
("churn_arr","Churned ARR","sales","sales","SUM(churn_arr)","sum","INR","lower_better","ARR lost to churn","churned arr"),
("deals_won","Deals Won","sales","sales","SUM(deals_won)","sum","count","higher_better","Number of deals won","deals won"),
("marketing_spend","Marketing Spend","marketing","marketing","SUM(spend)","sum","INR","lower_better","Total marketing spend (channel mix: search/social/email/events)","marketing spend,ad spend"),
("impressions","Impressions","marketing","marketing","SUM(impressions)","sum","count","higher_better","Ad impressions","impression"),
("mqls","MQLs","marketing","marketing","SUM(mqls)","sum","count","higher_better","Marketing qualified leads","mql"),
("sqls","SQLs","marketing","marketing","SUM(sqls)","sum","count","higher_better","Sales qualified leads","sql leads"),
("cac","Customer Acquisition Cost","marketing","marketing","SUM(spend)/NULLIF(SUM(new_customers),0)","ratio","INR","lower_better","Spend per new customer","cac,acquisition cost"),
("roas","ROAS","marketing","marketing","SUM(attributed_revenue)/NULLIF(SUM(spend),0)","ratio","x","higher_better","Return on ad spend","roas,return on ad"),
("mql_to_sql_pct","MQL to SQL %","marketing","marketing","100.0*SUM(sqls)/NULLIF(SUM(mqls),0)","ratio","%","higher_better","Lead conversion","mql to sql"),
("orders","Orders","operations","operations","SUM(orders)","sum","count","higher_better","Orders fulfilled","orders"),
("on_time_delivery_pct","On-Time Delivery %","operations","operations","100.0*SUM(on_time_orders)/NULLIF(SUM(orders),0)","ratio","%","higher_better","On-time orders / orders","on-time,on time,delivery"),
("defect_rate_pct","Defect Rate %","operations","operations","100.0*SUM(defects)/NULLIF(SUM(orders),0)","ratio","%","lower_better","Defects / orders","defect,quality"),
("cost_per_unit","Cost per Unit","operations","operations","SUM(total_cost)/NULLIF(SUM(units),0)","ratio","INR","lower_better","Cost per unit produced","cost per unit,unit cost"),
("capacity_utilisation_pct","Capacity Utilisation %","operations","operations","100.0*SUM(units)/NULLIF(SUM(capacity),0)","ratio","%","higher_better","Units / capacity","capacity,utilisation"),
("units_produced","Units Produced","operations","operations","SUM(units)","sum","count","higher_better","Units produced","units produced,production"),
("headcount","Headcount","hr","hr","AVG(headcount)","avg","count","higher_better","Average headcount","headcount,employees"),
("hires","Hires","hr","hr","SUM(hires)","sum","count","higher_better","New hires","hires,hiring"),
("attrition_pct","Attrition % (annualised)","hr","hr","100.0*SUM(leavers)*365.0/NULLIF(AVG(headcount)*COUNT(*),0)","ratio","%","lower_better","Annualised leavers / headcount","attrition,turnover,leavers"),
("enps","eNPS","hr","hr","AVG(enps)","avg","score","higher_better","Employee NPS","enps,employee nps,engagement"),
("time_to_hire_days","Time to Hire","hr","hr","AVG(time_to_hire_days)","avg","days","lower_better","Days to fill roles","time to hire"),
("training_hours","Training Hours","hr","hr","SUM(training_hours)","sum","hours","higher_better","Training hours delivered","training"),
("nps","NPS","customer","customer","AVG(nps)","avg","score","higher_better","Customer Net Promoter Score","nps,net promoter"),
("csat","CSAT","customer","customer","AVG(csat)","avg","score","higher_better","Customer satisfaction (1-5)","csat,satisfaction"),
("active_customers","Active Customers","customer","customer","AVG(active_customers)","avg","count","higher_better","Average active customers","active customers"),
("churn_pct","Customer Churn %","customer","customer","100.0*SUM(churned_customers)/NULLIF(AVG(active_customers),0)","period_ratio","%","lower_better","Churned / active customers per period","churn,customer churn"),
("support_sla_pct","Support SLA %","customer","customer","100.0*SUM(tickets_within_sla)/NULLIF(SUM(tickets),0)","ratio","%","higher_better","Tickets resolved within SLA","sla,support"),
("ltv","Customer Lifetime Value","customer","customer","AVG(ltv)","avg","INR","higher_better","Average LTV","lifetime value,ltv"),
]
ROLLUP_TXT = {"sum": "Additive: sum over period; targets scale with period length",
              "avg": "Level/snapshot: average over period", "ratio": "Ratio of aggregates: recompute numerator/denominator over the period (never average daily ratios)",
              "period_ratio": "Ratio of aggregates; target scales with period length"}

def main():
    con = duckdb.connect()
    for t in ["finance","sales","marketing","operations","hr","customer"]:
        con.execute(f"create view {t} as select * from read_csv_auto('{(ROOT/'data'/f'{t}.csv').as_posix()}')")
    rng = np.random.default_rng(11); ms, tg = [], {}
    for k, name, dom, tab, sql, roll, unit, dirn, desc, al in K:
        df = con.execute(f"select date_trunc('month',date) p, {sql} v from {tab} group by 1 order by 1").df()
        v = float(df.v.iloc[-2])  # last full month
        f = rng.uniform(.97, 1.6) if dirn == "higher_better" else rng.uniform(.55, 1.03)
        target = round(v * f, 4)
        ms.append(dict(name=k, display_name=name, description=desc, sql=sql, table=tab, dimensions=["month","quarter","weekday"] + (["channel"] if k=="marketing_spend" else []) + (["department"] if k=="attrition_pct" else []),
            aggregation=roll, unit=unit, target_value=target, direction=dirn, owner_domain=dom, rollup_rule=ROLLUP_TXT[roll], aliases=[a for a in al.split(",")], rollup=roll))
        mult = 1 if roll in ("avg", "ratio") else 12; q = 1 if roll in ("avg","ratio") else 3
        tg[k] = dict(quarterly=round(target*q, 4), annual=round(target*mult, 4), monthly=target)
    (ROOT/"semantic_layer/metrics.yml").write_text(yaml.safe_dump({"metrics": ms}, sort_keys=False, allow_unicode=True))
    (ROOT/"semantic_layer/targets.yml").write_text(yaml.safe_dump({"note": "Demo targets: last full month x seeded stretch factor", "targets": tg}, sort_keys=False))
    (ROOT/"config/health_weights.json").write_text(json.dumps(dict(finance=.25, sales=.20, marketing=.15, operations=.15, hr=.10, customer=.15), indent=2))
    users = {}
    for r in ["CEO","CFO","CMO","COO","CHRO","Board","Analyst","Admin"]:
        salt = os.urandom(16).hex(); h = hashlib.pbkdf2_hmac("sha256", b"ExecuAI@Demo1", bytes.fromhex(salt), 200_000).hex()
        users[r.lower()] = dict(role=r, salt=salt, hash=h)
    if not (ROOT/"config/users.json").exists(): (ROOT/"config/users.json").write_text(json.dumps(users, indent=2))
    print(len(ms), "KPIs written")
if __name__ == "__main__": main()
