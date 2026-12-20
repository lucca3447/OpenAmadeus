import React from 'react';
import type { AvatarRendererKind, AvatarStageProps } from '../types/avatar';
import { AmadeusSpriteView } from './AmadeusSpriteView';

export type { AvatarRendererKind, AvatarStageProps };

export interface PluggableAvatarStageProps extends AvatarStageProps {
  renderer?: AvatarRendererKind;
}

export const AvatarStage: React.FC<PluggableAvatarStageProps> = ({
  renderer = 'sprite_25d',
  ...stageProps
}) => {
  switch (renderer) {
    case 'sprite_25d':
      return <AmadeusSpriteView {...stageProps} living25d />;
    case 'sprite_2d':
    default:
      return <AmadeusSpriteView {...stageProps} living25d={false} />;
  }
};
