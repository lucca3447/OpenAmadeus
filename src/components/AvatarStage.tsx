import React, { Suspense } from 'react';
import type { AvatarRendererKind, AvatarStageProps } from '../types/avatar';
import { AmadeusSpriteView } from './AmadeusSpriteView';

const LazyVrmAvatarStage = React.lazy(() => import('./VrmAvatarStage'));
const LazyLive2DAvatarStage = React.lazy(() => import('./Live2DAvatarStage'));

export type { AvatarRendererKind, AvatarStageProps };

export interface PluggableAvatarStageProps extends AvatarStageProps {
  renderer?: AvatarRendererKind;
}

export const AvatarStage: React.FC<PluggableAvatarStageProps> = ({
  renderer = 'sprite_25d',
  ...stageProps
}) => {
  switch (renderer) {
    case 'vrm_3d':
      return (
        <Suspense fallback={<div className={stageProps.className || 'w-full h-full'} />}>
          <LazyVrmAvatarStage {...stageProps} />
        </Suspense>
      );
    case 'live2d':
      return (
        <Suspense fallback={<div className={stageProps.className || 'w-full h-full'} />}>
          <LazyLive2DAvatarStage {...stageProps} />
        </Suspense>
      );
    case 'sprite_25d':
      return <AmadeusSpriteView {...stageProps} living25d />;
    case 'sprite_2d':
    default:
      return <AmadeusSpriteView {...stageProps} living25d={false} />;
  }
};
