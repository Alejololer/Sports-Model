from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ('propbets', '0002_match_api_football_id_team_api_football_id_and_more'),
    ]

    operations = [
        migrations.AddField(
            model_name='sentimentscore',
            name='acclimatization_prep',
            field=models.FloatField(
                default=0.0,
                help_text='0-10 Scale. 10 = team explicitly trained at altitude this week to prepare for a high-altitude away match',
            ),
        ),
    ]
