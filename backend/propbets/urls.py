from django.urls import path, include
from rest_framework.routers import DefaultRouter
from .views import MatchViewSet, PredictionViewSet, run_analysis, pipeline_status, train_model_view, lookback_status

router = DefaultRouter()
router.register(r'matches', MatchViewSet)
router.register(r'predictions', PredictionViewSet)

urlpatterns = [
    path('', include(router.urls)),
    path('run-analysis/', run_analysis, name='run-analysis'),
    path('train-model/', train_model_view, name='train-model'),
    path('status/', pipeline_status, name='pipeline-status'),
    path('lookback/', lookback_status, name='lookback-status'),
]