# Databricks notebook source
# MAGIC %md
# MAGIC # 02   Build Eval Dataset Example
# MAGIC
# MAGIC Creates an evaluation dataset in Unity Catalog to be used with `corp_agent_framework.eval_profiles`.

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql import Row

spark = SparkSession.builder.getOrCreate()

# COMMAND ----------

# Example eval dataset for a support agent
eval_data = [
    Row(
        request="How do I reset my password?",
        expected_response="To reset your password, go to the login page and click 'Forgot Password'. You will receive an email with instructions.",
    ),
    Row(
        request="What is the refund policy?",
        expected_response="Our refund policy allows returns within 30 days of purchase. Please open a ticket with your order ID for processing.",
    ),
    Row(
        request="How do I contact support?",
        expected_response="You can contact support by opening a ticket at support.acme.com or by calling 1-800-ACME-HELP.",
    ),
]

df = spark.createDataFrame(eval_data)
df.write.mode("overwrite").saveAsTable("main.eval.support_faq_v1")

print("Eval dataset written to main.eval.support_faq_v1")
