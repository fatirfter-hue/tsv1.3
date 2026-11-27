from pathlib import Path


CONF_PATH = Path(__file__).resolve().parent.parent / "conf.txt"
CONFIRMATION = "confirm_not_paid=true"
NOTICE = """TrainSV is FREE SOFTWARE. If you have paid for access to TrainSV, cease use immediately, request a refund, and file a report of the seller to the marketplace or platform the purchase was made on. Press Y to confirm that you have NOT paid for TrainSV.

TrainSV 是免费软件。如果您付费获取了 TrainSV，请立即停止使用、申请退款，并向购买所在的市场或平台举报卖家。按 Y 确认您没有为 TrainSV 付费。

TrainSV は無料のソフトウェアです。TrainSV の利用にお金を支払った場合は、直ちに使用を中止し、返金を請求して、購入したマーケットプレイスまたはプラットフォームに販売者を通報してください。TrainSV にお金を支払っていないことを確認するには Y を押してください。

TrainSV는 무료 소프트웨어입니다. TrainSV 이용을 위해 비용을 지불했다면 즉시 사용을 중단하고 환불을 요청한 뒤, 구매한 마켓플레이스 또는 플랫폼에 판매자를 신고하세요. TrainSV에 비용을 지불하지 않았음을 확인하려면 Y를 누르세요.

TrainSV es SOFTWARE GRATUITO. Si ha pagado por acceder a TrainSV, deje de usarlo inmediatamente, solicite un reembolso y denuncie al vendedor en el mercado o la plataforma donde realizó la compra. Pulse Y para confirmar que NO ha pagado por TrainSV.

TrainSV est un LOGICIEL GRATUIT. Si vous avez payé pour accéder à TrainSV, cessez immédiatement de l’utiliser, demandez un remboursement et signalez le vendeur à la place de marché ou à la plateforme où l’achat a été effectué. Appuyez sur Y pour confirmer que vous n’avez PAS payé pour TrainSV.

TrainSV — БЕСПЛАТНОЕ ПРОГРАММНОЕ ОБЕСПЕЧЕНИЕ. Если вы заплатили за доступ к TrainSV, немедленно прекратите использование, запросите возврат средств и сообщите о продавце на торговой площадке или платформе, где была совершена покупка. Нажмите Y, чтобы подтвердить, что вы НЕ платили за TrainSV."""


def confirm_not_paid() -> None:
    try:
        if CONF_PATH.read_text(encoding="utf-8").strip() == CONFIRMATION:
            return
    except (OSError, UnicodeError):
        pass

    print(NOTICE, flush=True)
    try:
        answer = input("[Y]: ")
    except (EOFError, KeyboardInterrupt):
        raise SystemExit(1) from None
    if answer.strip().lower() != "y":
        raise SystemExit(1)
    try:
        CONF_PATH.write_text(CONFIRMATION + "\n", encoding="utf-8")
    except OSError as error:
        raise SystemExit(f"Cannot save confirmation to {CONF_PATH}: {error}") from None
